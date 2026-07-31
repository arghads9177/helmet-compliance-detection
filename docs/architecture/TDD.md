# Technical Design Document — Helmet Compliance Detection (POC)

**Author:** Argha Dey Sarkar | **Date:** 2026-07-20 | **PRD:** `docs/requirements/PRD.md` | **Status:** Draft

## 1. Architecture Overview

Single fine-tuned YOLOv11n model, one inference pass per frame. No separate person detector +
helmet-association step — each detected box is directly classified `helmet` or `no_helmet`
(spec §4). A background worker thread owns the camera loop and feeds a shared state object
that both the REST API and the Angular dashboard read from.

```mermaid
flowchart LR
  A[Mobile Camera<br/>MJPEG/HTTP] --> B[Inference Worker<br/>ml.inference]
  B --> C[Postprocess<br/>ml.postprocessing]
  C --> D{Compliance<br/>State Machine}
  D -->|no_helmet, new violation| E[Evidence Snapshot<br/>+ Event]
  D -->|status/counts every frame| F[LiveState<br/>shared, lock-guarded]
  E --> G[(SQLite<br/>events)]
  E --> H[Snapshot Storage<br/>filesystem]
  F --> I[FastAPI<br/>api-services]
  G --> I
  H --> I
  I --> J[Angular Dashboard<br/>ui-services]
```

## 2. Model Selection & Rationale

| Sub-task | Chosen model | Alternatives considered | Why chosen (accuracy/latency/license/data-fit) |
|---|---|---|---|
| Person compliance detection | YOLOv11n, fine-tuned, 2 classes (`helmet`, `no_helmet`) | YOLOv11s/m (bigger); separate person-detector + helmet-classifier two-stage pipeline | `n` is the smallest variant and the spec's explicit base model (§7); meets the 15–20 FPS GPU / 10–15 FPS CPU budget (§14) at typical mobile-camera person-scale boxes. Two-stage association was rejected per spec §4 — a single-model full-person classification removes an entire pipeline stage and reduces latency + engineering surface for a POC. Escalate to `s`/`m` only if Phase 3 test-set metrics miss the PRD §2 targets after the leverage order (more data → annotation → augmentation → hyperparameters) is exhausted. |

Transfer learning from COCO-pretrained `yolo11n.pt` — never trained from scratch (skill
convention; also faster convergence on a ~1,500–3,000 image POC dataset). Ultralytics
license (AGPL-3.0 by default) is acceptable for this internal POC; flagged in PRD §6 for
review before any commercial/production redistribution.

## 3. Data Pipeline Design

- **Format:** YOLO (`images/`, `labels/`, `dataset.yaml` with `nc: 2`), mapped
  `data/raw/` (immutable: collected still images + raw mobile video) → `data/interim/`
  (auto-labels, extracted frames, reviewed-but-unmerged labels, quarantined rejects) →
  `data/processed/` (final assembled train/val/test split, the only thing training reads).
- **Intake validation:** `scripts/validation/validate_raw_images.py` runs on `data/raw/`
  *before* any labelling — full-decode corruption check, plus exact (SHA-256) and perceptual
  duplicate detection. Duplicates are removed at intake rather than at split time, because a
  duplicate that survives into two splits leaks the test set into training and silently
  inflates every metric downstream.
- **Ingestion & preprocessing:** `scripts/preprocessing/extract_frames.py` (video → frames,
  every 5th frame high-movement / every 10th low-movement, spec §6.3).
- **Annotation workflow:** two paths converge on the same policy (spec §6.4 — full-person box,
  helmet-in-hand → `no_helmet`, facing-away-with-helmet → `helmet`, truncation rule), both
  reviewed in **Label Studio** (substituted for CVAT; same role):
  - Phase 1 (public still images): `scripts/annotation/auto_label_persons.py` pre-annotates
    person boxes with a COCO detector. Classes come from
    `ml/preprocessing/relabel_person_boxes.py`'s helmet-zone geometry when the source ships
    head/equipment boxes (VOC `.xml` or YOLO `.txt`), and otherwise default to `no_helmet` for
    the reviewer to set — the fail-loud direction, since an unfixed box then shows as a false
    alarm rather than a missed violation.
  - Phase 2 (mobile): hand-annotated with video interpolation (label every ~10th frame,
    interpolate, review).
- **Split strategy:** by source type, never a plain random split over frames —
  - still images (`scripts/dataset_split/split_dataset.py`): seeded 80/10/10 **stratified by
    each image's class composition** (`helmet_only` / `no_helmet_only` / `mixed` /
    `background`), so a small val/test split cannot end up starved of `no_helmet` examples;
  - video frames (`scripts/dataset_split/split_by_video.py`): **by source clip** — no frame
    from one clip may appear in more than one split, to prevent near-duplicate leakage.

  Split file lists committed to `data/metadata/splits/`.
  Background negatives (5–10% of total, spec §6.5): hard negatives preferred (unattended
  helmets, hi-vis on hooks, mannequins, posters, deployment-scene machinery), empty
  `.txt` label files, no third class added.
- **Augmentation policy** (mirrors `configs/training.yaml`): horizontal flip, HSV, mosaic —
  yes. Vertical flip — **no** (people are always upright in this domain). Rotation/perspective
  — mild only (handheld mobile camera at eye level, not top-down CCTV, so extreme geometric
  distortion doesn't match the deployment distribution).
- **Dataset versioning:** datasets are gitignored; versioned externally as dated Drive
  archives. `helmet-dataset-v1` (the Kaggle-derived build) was **rejected and deleted**, and
  its version string is retired rather than reused, so no model can cite an ambiguous
  dataset. Current: `helmet-dataset-v2` (reviewed public still images, feeds training
  Round 1); the mobile-recording merge becomes `v3` and feeds Round 2. Version string
  recorded in `data/metadata/dataset_info.json` and cited in each model's
  `artifacts/experiment_results/<version>/metadata.json`.

## 4. Training Design

**Deliberate deviation from the skill's default convention** (config-driven
`ml/training/train.py` + `configs/training.yaml`): for this POC, training runs entirely
inside a single self-contained Colab notebook (`notebooks/02_training.ipynb`), with all
hyperparameters set in one clearly-marked config cell rather than an external YAML. Rationale:
the dataset is manually uploaded to Google Drive (not pulled programmatically), and the user
wants a plain, linear notebook without an intermediate training-wrapper module for this POC's
scope. Trade-off accepted: training is not CLI-re-runnable; the executed notebook (with
outputs) plus Ultralytics' auto-generated `args.yaml` per run become the record of what
produced each model, and `args.yaml` is what `metadata.json` cites for hyperparameters.

- **Framework:** Ultralytics YOLOv11 (`pip install ultralytics`, version pinned in the
  notebook so Round 1 and Round 2 are comparable).
- **Base weights:** `yolo11n.pt` (COCO-pretrained).
- **Key hyperparameters** (set in the notebook's config cell — see
  `docs/implementation-plan.md` § Colab Training Notebook Plan for the exact list): epochs,
  `imgsz=640`, `batch=16–32`, optimizer, learning rate, `patience` (early stopping — important
  on Colab's session-time budget).
- **Experiment tracking:** Ultralytics' native per-epoch console output + `results.csv`;
  Weights & Biases optional if the user wants cross-session visibility (not required for POC
  scale).
- **Cloud GPU plan:** Google Colab, T4 GPU runtime. Two rounds: Round 1 on the Phase-1-only
  dataset (pipeline validation), Round 2 on the combined dataset (final demo model) — same
  notebook, re-run against updated Drive contents.
- **Checkpoint/export policy:** `best.pt`/`last.pt`/`results.csv`/`args.yaml` saved to Drive
  immediately post-training (Colab VMs are ephemeral), then downloaded into
  `artifacts/checkpoints/round<N>/`. ONNX export (`model.export(format="onnx")`) alongside,
  into `artifacts/exported_models/`.
- **Metadata JSON per run:** `artifacts/experiment_results/<version>/metadata.json` —
  dataset version (§3 above), hyperparameters from `args.yaml`, test-set metrics (§5 below),
  export formats, git commit of the code state at training time.

## 5. Evaluation Design

- **Primary metric + target:** mAP50 ≥ 0.75 on the **held-out test split**; per-class
  precision/recall on `no_helmet` ≥ 0.80/0.80 (PRD §2) — `no_helmet` recall is weighted
  higher in practice since a missed violation is the costlier error (PRD §7).
- **Evaluation slices:** overall + per-class (`helmet` vs `no_helmet`, since the dataset is
  intentionally imbalanced); qualitative error-analysis slices in
  `notebooks/04_error_analysis.ipynb` — false positive/negative, small/occluded objects,
  hand-carried-helmet and facing-away edge cases (spec §6.4 policy boundaries).
  - **Test-set metrics are produced inside the training notebook itself** (`model.val(split="test")`,
    step 4 of the notebook — see §4 above), not by a separate `ml/evaluation/evaluate.py`
    module; Phase 3 consumes those outputs rather than re-running evaluation.
- **Operating threshold selection:** confidence/IoU/NMS thresholds tuned in Phase 3/4 and
  stored in `configs/inference.yaml`, favoring `no_helmet` recall within the precision floor
  (PRD §7).
- **Latency benchmark protocol:** `tests/performance/` measures FPS and end-to-end latency
  (frame in → alert/API-visible) on the actual target hardware against the PRD §2 / spec §14
  budget (15–20 FPS GPU / 10–15 FPS CPU, <1s latency), re-verified through the deployed API
  (not the bare model) in Phase 7 to catch preprocessing drift.

## 6. Module Design (ml/ layout)

| Module | Responsibility | Key public functions/classes |
|---|---|---|
| `ml/preprocessing/` | Relabeling pipeline: COCO person detection + helmet-zone heuristic against a source dataset's head/equipment boxes (VOC or YOLO), reusable across public sources (spec §6.2) | `relabel_image(detections, source_labels, conf_threshold, helmet_zone_fraction) -> yolo_labels`; `parse_voc_annotation_file(path, keep_names)` |
| `ml/training/` | **Not used for the actual training run** (see §4 deviation) — reserved for any future promotion of notebook-proven logic if this POC extends past demo scope | — |
| `ml/inference/` | Load `ml/models/best.pt`; run inference on image/video/webcam/MJPEG-stream inputs | `Predictor.predict(frame) -> list[Detection]`, `run_on_image/video/webcam/stream(...)` |
| `ml/evaluation/` | Error-analysis support for `notebooks/04_error_analysis.ipynb` (test-set metrics themselves come from the training notebook, §5) | helpers for failure-case categorization |
| `ml/postprocessing/` | Business rules: compliance state machine (FR-4/5/6), evidence snapshot rendering (FR-7) | `ComplianceStateMachine.update(detections) -> Event \| None`, `render_evidence(frame, detections, timestamp) -> (annotated_jpg, original_jpg)` |

## 7. Configuration

New `configs/*.yaml` keys and `.env` variables this project introduces:

| Config | Key | Type | Default | Purpose |
|---|---|---|---|---|
| `configs/inference.yaml` | `model_weights` | path | `ml/models/best.pt` | Promoted model path |
| `configs/inference.yaml` | `conf_threshold` | float | 0.35 | Detection confidence floor (tuned per §5) |
| `configs/inference.yaml` | `iou_threshold` | float | 0.5 | NMS IoU |
| `configs/inference.yaml` | `violation_grace_frames` | int | ~15 (≈1s @15FPS) | Consecutive clear frames required before `VIOLATION_ACTIVE → NO_VIOLATION` reset (flicker robustness — see Implementation Plan Spec Gap #3) |
| `configs/inference.yaml` | `alert_cooldown_seconds` | int | 5–10 | Minimum spacing between successive events (spec §17 #6) |
| `configs/api.yaml` | `snapshot_dir` | path | `outputs/inference/images/` (dev) / service-configured | Evidence image storage root |
| `api-services/config/.env` | `CAMERA_URL` | str | — | MJPEG/HTTP mobile camera URL (spec FR-1 example: `http://192.168.x.x:8080/video`) |
| `api-services/config/.env` | `API_HOST` / `API_PORT` | str/int | `0.0.0.0` / `8000` | FastAPI bind address |

## 8. API / Integration Design

FastAPI (`api-services/`). Endpoints per spec §8 FR-10 plus one addition required to satisfy
the §9 live-view UI requirement (documented as Spec Gap #1 in `docs/implementation-plan.md`):

| Endpoint | Method | Response | Notes |
|---|---|---|---|
| `/api/status` | GET | camera status, total persons, helmet/no-helmet counts, last violation time | Reads `LiveState` |
| `/api/events` | GET | recent events list | Reads SQLite |
| `/api/events/{id}` | GET | single event | Reads SQLite |
| `/api/events/{id}/snapshot` | GET | evidence image (JPEG) | Reads filesystem |
| `/api/health` | GET | model loaded, version, device | |
| `/api/stream` | GET | `multipart/x-mixed-replace` MJPEG feed of annotated frames | Added — no equivalent in spec §8, required by §9 |

**Concurrency model:** a single background thread owns the camera loop
(`api-services/app/services/`), writing frame results into a lock-guarded `LiveState` object;
all endpoints read from `LiveState`/SQLite and never touch the camera or model on the request
path. Event writes (snapshot + SQLite row) happen inside the worker when the compliance state
machine emits an event. No authentication (out of scope, spec §3).

## 9. Deployment Design

- **Export path:** PyTorch (`best.pt`) → ONNX (`model.export(format="onnx")`) →
  **OpenVINO** (`model.export(format="openvino")`, static shape). **Deviation from the
  original plan** ("TensorRT/OpenVINO not needed"), made once Phase 8 deployment was
  actually tried on this project's real target hardware — a CPU-only dev machine, not the
  local-GPU-workstation this section originally assumed: PyTorch eager mode doesn't use
  the CPU's vectorized kernels the way OpenVINO's graph compiler does, so the same FP32
  weights ran ~3x faster (~586ms → ~170-200ms/frame) purely from the runtime-format
  change, no accuracy difference. `configs/inference.yaml`'s `model_weights` points at
  the OpenVINO IR (`ml/models/best_openvino_model/`); `scripts/evaluation/promote_model.py`
  regenerates it on every promotion so it can't go stale relative to `best.pt`.
- **Quantization:** still not planned for the POC — the OpenVINO export above is FP32, no
  quantization; revisit only if a future CPU target still misses the 10–15 FPS floor.
- **Serving:** FastAPI (`api-services/`), Uvicorn.
- **Docker:** prepared as a stretch goal only — spec §3 explicitly excludes Docker/Kubernetes
  from the POC's required scope; the scaffold's `docker/` directory exists but isn't on the
  critical path.
- **Target hardware:** local PC or local GPU workstation running the camera against the same
  network as the mobile IP-Webcam device.
- **Resource limits:** none formally enforced for a single-stream POC; latency/FPS budget from
  PRD §2 is the operative constraint, verified in Phase 7.

## 10. Testing Plan

- **Unit** (`ml/tests/`): relabeling geometry (`relabel_person_boxes`), compliance state
  machine (appear → single event → no duplicate → grace-period flicker tolerance → reset →
  new event), evidence rendering.
- **Integration** (`tests/integration/`): dataset pipeline over `tests/fixtures/` images;
  `api-services` calling into `ml/inference` end to end on a tiny model/fixture clip.
- **Smoke / end-to-end** (`tests/end_to_end/`): the scaffold's smoke stub, replaced once a
  model exists with a real fixture-clip → API → event-in-SQLite check; re-run after every
  model promotion.
- **Performance** (`tests/performance/`): FPS + end-to-end latency vs PRD §2 targets, on
  target hardware, through the deployed API (not the bare model).
- **Functional/accuracy/stress** (Phase 7, spec-driven): every FR-1–FR-10 behavior, re-verified
  success criteria through the deployed pipeline, camera-disconnect/reconnect recovery.

## 11. Monitoring & Feedback Loop

Out of scope for production-style monitoring (spec §3/§18 exclude it), but within the POC:
- All services log via `configs/logging.yaml` → `outputs/logs/` (never `print()`); camera
  disconnects and dropped frames logged at `WARNING`, model/version load at `INFO` on startup.
- Hard cases surfaced during Phase 3 error analysis (`notebooks/04_error_analysis.ipynb`) feed
  back into Phase 1 annotation fixes or Phase 2 retraining, per the Phase 3 optimization
  leverage order (more data → annotation → augmentation → hyperparameters → bigger model).
- No automatic retraining pipeline or drift detection for this POC (spec §18, future
  production enhancement).

## 12. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| `no_helmet` class scarcity in the public source (biased toward compliant workers) | High | Medium — poor recall on the class that matters most | Class-balance audit after review (spec §6.2) + supplement if needed, target ≥65/35 balance |
| Phase-2 mobile recordings too small/homogeneous to shift domain accuracy meaningfully | Medium | Medium — Round 2 model doesn't clear the live-camera accuracy bar | Explicit hard-case coverage in the recording plan (helmet-in-hand, facing away, occlusion, varied distance/angle/lighting); Phase 3 error analysis targets these categories directly |
| Colab session disconnect loses an in-progress training run | Medium | Medium — wasted GPU time, re-run needed | `patience` early stopping; save `best.pt`+`args.yaml`+`results.csv` to Drive immediately after training completes, not only at notebook end |
| Presence-based duplicate suppression (no tracking) undercounts simultaneous violators as one event | Certain (by design) | Low for a POC | Documented and accepted trade-off (Implementation Plan Spec Gap #3) — tracking is explicitly out of scope; acceptable since FR-4 is worded at frame level, not per-person |
| Mobile IP-Webcam stream drops mid-demo | Medium | Medium — dashboard freezes or errors | Camera-disconnect retry with backoff in the inference worker; `camera_connected` flag surfaced via `/api/status` and the dashboard's connection indicator (spec §17 #3) |
| Ultralytics AGPL-3.0 licensing becomes a blocker if the POC evolves toward external distribution | Low (for POC) | Medium (for production) | Flagged in PRD §6; revisit before any commercial/production redistribution, not before this POC |

---
_Saved to `docs/architecture/TDD.md`._
