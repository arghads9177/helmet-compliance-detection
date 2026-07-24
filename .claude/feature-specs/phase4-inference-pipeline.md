# Phase 4 — Inference Pipeline

**Spec sections used:** PRD §2, spec §5/§8 FR-1–FR-9, §13 alert state machine.
**Depends on:** `ml/models/best.pt` (Round 1, provisional — Phase 3 gate waived, see
`docs/implementation-plan.md`).

## Scope

1. `ml/inference/predictor.py` — `Detection` dataclass + `Predictor` wrapping the
   promoted YOLO model; loads config from `configs/inference.yaml`.
2. `ml/inference/video.py` — `iter_frames(source)` unifies image path / video path /
   webcam index / MJPEG-HTTP URL through `cv2.VideoCapture` (all four accepted source
   types); `run_stream(...)` drives predictor + optional compliance state machine +
   evidence saving over any of those sources, writing an annotated output video.
3. `ml/postprocessing/compliance_state.py` — `ComplianceStateMachine` implementing
   FR-4/5/6 (§13): `NO_VIOLATION` / `VIOLATION_ACTIVE`, presence-based (no per-person
   tracking — out of scope per spec §3), grace-period reset (`violation_grace_frames`),
   cooldown (`alert_cooldown_seconds`).
4. `ml/postprocessing/evidence.py` — FR-7: `draw_detections`, `render_evidence`
   (annotated + original frame, burned-in timestamp), `save_evidence` (writes both to
   `outputs/inference/images/`).
5. `scripts/inference/run_inference.py` — thin CLI, four subcommands (`image`, `video`,
   `webcam`, `stream`) calling into the above; the only place config is read and
   `setup_logging()` is called.
6. Tests: `ml/tests/test_compliance_state.py` (pure state-machine logic — appear → event
   → no duplicate → flicker-tolerant → reset → new event, mirrors FR-5 table exactly),
   `ml/tests/test_evidence.py` (drawing/rendering, no model needed),
   `tests/integration/test_inference_pipeline.py` (real `best.pt` against a synthetic
   fixture image/video, end to end through the CLI-level functions).

## Explicitly out of scope (per spec §3/§8.2)

- Person tracking / re-identification (presence-based semantics only).
- Polygon ROI / restricted zones.
- Multiple cameras.

## Gate → Phase 5

All four modes runnable from CLI against `ml/models/best.pt`; annotated snapshots land
in `outputs/inference/images/`; state-machine and postprocessing unit tests pass.
