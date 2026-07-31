# Performance Report — v4

`Predictor.predict` latency over 30 real test-split images (CPU, this dev machine -- not the target GPU/edge hardware named in the PRD, see caveat below).

- Mean latency: 776.3 ms
- Median latency: 775.9 ms
- p95 latency: 937.6 ms
- Derived FPS (1000 / mean latency): 1.29

## Verdict vs spec §14 NFRs

- End-to-end latency budget (< 1000 ms, hardware-agnostic): ✅ met (mean 776.3 ms).
- FPS targets (15-20 FPS GPU / 10-15 FPS CPU) are **not asserted here** -- this dev environment has no dedicated GPU and is not the target deployment hardware (Phase 8). The measured FPS above is reported for the record; re-measure on target hardware during Phase 8 deployment before treating it as a pass/fail.
