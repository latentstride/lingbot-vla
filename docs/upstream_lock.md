# Upstream references and runtime gates

- LIBERO uses commit `8f1084e3132a39270c3a13ebe37270a43ece2a01`. Phase 1 will verify the trusted
  initial-state loader, Python 3.8 dependency combination and headless EGL on Colab. The OpenPI
  simulator example uses Python 3.8 and robosuite 1.4.1. The shared CPU protocol remains
  Python 3.8 compatible. [LIBERO source](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)
- π0.5 uses the official OpenPI JAX LIBERO checkpoint, pinned upstream source and the checkpoint's
  LIBERO quantile statistics. Both cameras rotate 180° and resize to 224×224. The adapter returns
  seven postprocessed action values per step from the native 10×32 chunk. Phase 2 records the
  per-object GCS generation and integrity manifest. [OpenPI serving configuration](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/scripts/serve_policy.py)
- LingBot uses a **community LIBERO post-training checkpoint of the official
  `robbyant/lingbot-vla-4b` base** as a conditional Phase 2 candidate. It uses the pinned
  VLADrop source, Qwen processor, two 180°-rotated 224×224 images, and the matching LIBERO statistics
  (state 8, action 7 after stats slicing). Before comparative scoring, check the release's use
  terms, obtain or verify the export config, strictly load with zero missing or unexpected keys,
  confirm both cameras and stats, validate finite and plausible 50×7 output and run 1–2 closed-loop
  smoke episodes. Keep this candidate blocked if a gate is unresolved. [Community model card](https://huggingface.co/s1ghhh/VLADrop_LingbotVLA_LIBERO_Baseline/tree/8ca0504246acacd250ed5dcf1f6bab407505e6d2)
- Phase 4 uses the same pinned OpenPI `pi05_libero` JAX checkpoint across all three controllers.
  RTC applies the paper's inference-time VJP and soft masking at the native 10-step horizon.
  [RTC paper](https://arxiv.org/html/2506.07339v2) · [Phase 4 protocol](protocol.md#phase-4-simulated-clock-execution)
