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
horizon in canonical 7D action space. The synchronous client executes five actions by default,
then replans. A synchronous wait adds wall time without advancing simulation.

## Asynchronous execution and RTC

One worker thread owns the in-flight HTTP request while the control loop advances independently.
The delay starts at client receipt and blocks delivery to the control queue for exactly the configured
interval on the client clock. Real control-loop wakeup can make measured delay longer.
The scheduler indexes actions by absolute target step, rejects stale or wrong-episode replies,
and counts elapsed control steps when it accepts a response. TE weights candidates by
`exp(alpha * (source_obs_step - newest_obs_step))`. The six arm values are averaged. Gripper uses
weighted sign voting, with the previous command on a tie. RTC supersedes future actions on receipt.
A starved async controller applies zero arm motion and holds the previous gripper command. A run
may terminate after the configured consecutive hold limit. The scheduling skeleton exposes holds,
source sequences and step alignment. Phase 4 will fix tick pacing and the request trigger after L4
measurements, using the same trigger and fallback in both async arms.

The RTC payload is optional on the first request. The previous model-space tensor is sliced at the
new observation step. `prev_chunk_start_step` equals that step. `prefix_horizon` is the estimated
number of old actions to be consumed during inference and delivery. `guidance_horizon` ends the
optional soft-overlap region. Both remain within the previous slice and native new horizon.
`action_space_id` identifies the policy-specific normalized coordinates, including revision and
normalizer. The canonical executed command and the model-space history use separate arrays.
The server adapter enforces the configured model-space dimension D. A backend can apply a guided
inpainting correction to its denoising velocity before Euler integration. Phase 0 Mock exercises
the handshake and slicing and does not implement denoising.

## Analytical latency envelope

At 20 Hz, the table assumes 100–150 ms of warm inference and up to roughly one tick of extra
transport or jitter, giving a planning envelope of 2–4 base steps. These are illustrative bounds
and require L4 measurement. For latency `d = ceil(total_ms * control_hz / 1000)`, the newly delivered
chunk has `max(H − d, 0)` usable steps. A one-in-flight pipeline needs at least `H ≥ 2d` to cover
the next request at the same cadence. Additional timing variation may require margin.
With these numbers H=10 requires d≤5 (≤250 ms total), and H=50 requires d≤25 (≤1250 ms total).

| Injected delay | Estimated d | H=10 usable steps | H=10 steady coverage | H=50 usable steps | H=50 steady coverage |
| --- | --- | --- | --- | --- | --- |
| 0 ms | 2–4 | 6–8 | Yes | 46–48 | Yes |
| 100 ms | 4–6 | 4–6 | d≤5 only | 44–46 | Yes |
| 200 ms | 6–8 | 2–4 | No | 42–44 | Yes |
| 300 ms | 8–10 | 0–2 | No | 40–42 | Yes |

Native OpenPI LIBERO H is 10. The community LingBot candidate exposes H=50. RTC model selection
is a separate decision before Phase 4, following Phase 2 L4 measurements.
