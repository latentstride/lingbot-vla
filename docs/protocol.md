# Protocol v1

One policy process serves a loopback HTTP connection. `GET /healthz` reports policy identity, chunk
horizon, and optional RTC capabilities. `POST /v1/reset` accepts an episode ID and the policy seed.
`POST /v1/infer` accepts MessagePack. The REQUEST and RESPONSE schemas describe its JSON projection.
Each projection encodes MessagePack binary buffers as base64. Actual MessagePack uses the binary type,
with raw row-major data, little-endian float32, and no compression. The server validates both shape
and byte size. Images are raw 256×256 RGB HWC, with two named camera entries. Model-specific resize,
rotation and normalization belong inside the adapter. The state vector is EE position, rotation
vector derived from an xyzw quaternion, then two gripper positions. The 7 action coordinates use
Panda OSC pose deltas and native gripper sign (+1 close, −1 open).

Request and response IDs, observable control step, sequence and episode must agree. The server caches
the latest request by ID and accepts identical replay until superseded by a newer sequence. The
adapter owns episode reset and RNG. A real adapter should derive inference noise from the episode
policy seed and request sequence, and measure `inference_time_ms` around model sampling with explicit
device synchronization. Preprocessing, postprocessing and queue timing are reported separately.
Clients measure round trip with their own monotonic clock. The response contains the full model
horizon in canonical 7D action space. In Phases 0–2 the synchronous client executes five actions
per response and its wait adds only wall time. Phase 4 drives all three modes on the simulation
clock described below.

## Phase 4 simulated-clock execution

The frozen `spatial_realtime.yaml` uses LIBERO-Spatial tasks `[0, 2, 4, 6, 8]`, each with official
initial-state indices `[0, 1, 2]`. All 12 mode/delay cells use the same OpenPI `pi05_libero`
JAX BF16 checkpoint, seed 7, ten warmup steps and at most 220 scored control steps. Each episode
ends on the official `env.check_success()`, an environment termination, or the control-step cap.
Policy noise uses a seed derived from benchmark seed, task and initial-state index and advances
once per request. The policy resets at the start of each episode.

Each tick applies one action and advances physics by 50 ms at 20 Hz. A single loopback worker
submits inference at observation tick `k`. The response becomes eligible before the action at
tick `k+d`, with `d = delay_ms / 50`. Early responses wait for that tick. If inference still runs
at `k+d`, the client joins the worker at that boundary, adding wall time while preserving the
simulated tick. A reply due at a trigger tick is installed before taking the next observation for
inference. At `d=0` the new response can supply the action at its trigger tick. `received_step`
and `applied_step` describe simulated delivery. `infer_ms_list` and `rtt_ms_list` retain real
sampling and HTTP round-trip measurements. A request still in flight when the episode ends
is logged with no simulated delivery.

- `sync_chunk` applies hold ticks until the response arrives, then executes its first five rows
  relative to the delivery tick. The next observation is taken after all five moves, so consecutive
  triggers are `s=5+d` ticks apart. Each action's observation age includes the pre-delivery wait.
- `async_te` and `rtc_guided` trigger every `s=max(5,d)` ticks. The chunk rows are indexed by
  observation tick, so a response starts at native row `d` with `H-d` available rows. TE retains
  overlapping candidates, averages each arm axis with weights `exp(0.1*(obs_step-newest_obs_step))`,
  and votes on gripper sign with the previous command on a tie. RTC replaces future candidates on
  every delivery.
- A tick with an empty plan applies zero to all six arm axes and repeats the last gripper command.
  The starting gripper command is `-1`. All empty ticks count as `hold_steps`, including the
  first `d` ticks and each synchronous wait. Each empty tick after the first async delivery also
  counts as one missed control deadline. An uncovered tick consumes the shared 220-step allowance
  and the episode can recover on the next scheduled delivery.

| Delay | `d` | Sync `s` | Sync playable at receipt | Async `s` | `H-d` async suffix | RTC hard `[0,h)` | RTC soft `[h,L)` | Async steady uncovered ticks per refresh |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 0 ms | 0 | 5 | 10 rows, 5 executed | 5 | 10 | empty | `[0,5)` | 0 |
| 100 ms | 2 | 7 | 10 rows, 5 executed | 5 | 8 | `[0,2)` | `[2,5)` | 0 |
| 200 ms | 4 | 9 | 10 rows, 5 executed | 5 | 6 | `[0,4)` | `[4,5)` | 0 |
| 300 ms | 6 | 11 | 10 rows, 5 executed | 6 | 4 | `[0,4)` | empty | 2 |

For both async modes the feasible continuous-coverage range is `d ≤ s ≤ H-d`. At `d=6`, request
0 delivers rows 6–9 at ticks 6–9. Request 1 is submitted at tick 6 and delivers at tick 12. The
controller holds at ticks 10 and 11 and records two misses. This pattern repeats while the episode
continues.

### RTC model-space conditioning

The first request has no prefix. Later requests slice the previous native `10×32` normalized
chunk at the new observation tick. `prev_chunk_start_step` equals that tick and `action_space_id`
identifies the model, checkpoint and normalization digest. Let `L=H-s` be the overlap and
`h=min(d,L)`. The client sets `prefix_horizon=h` and `guidance_horizon=L`. All entries at or
after `L` have zero mask weight. An observation before the prior chunk start or at or after its
end is invalid. At `d=6` only the four old rows actually available during the wait are guided.
The newly executed rows start at index 6, outside the directly weighted region.

For soft index `i`, let `c=(L-i)/(L-h+1)` and `W[i]=c*expm1(c)/expm1(1)`. Hard weights equal 1.
For OpenPI time `t` decreasing from 1 to 0, the denoised estimate is `x₀=xₜ-t*vₜ` and the
cotangent is `(target-x₀)*W`. The sampler subtracts its VJP from `vₜ` before the negative Euler
step. It clips the RTC time coefficient at 5 and the per-sample VJP L2 norm at 10. The policy
uses the stock ten denoising steps, and a zero guidance multiplier calls the stock sampler with
the identical PRNG key. [RTC paper, Sections 3.1–3.3](https://arxiv.org/html/2506.07339v2) · [Pinned OpenPI sampler](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py)

### Trajectory and comparison metrics

The trajectory includes TCP positions in meters before the first action and after each tick,
executed OSC increments, hold flags, missed-deadline flags, and effective observation age for
each action. Age is `(tick - source_obs_step) × 50 ms`, using the weighted mean source step in TE
and `null` on holds. TCP jerk is the RMS vector norm of the third forward finite difference
divided by `0.05³`. OSC smoothness is the RMS L2 change between consecutive six-axis increments.
Both include hold transitions. They are `null` when there are too few samples. The report uses
per-episode means for the two RMS metrics, means over successful episodes for completion steps,
and all episodes for total and mean simulated time, holds and misses. Simulated time includes all
scored waiting ticks and starts after the ten warmup ticks.
