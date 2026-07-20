# Helmet Compliance Detection (POC) — Implementation Plan

**Source spec:** `docs/helmet-compliance-poc-spec.md` (v1.1)
**Workflow followed:** cv-project-engineering skill, Level-1 POC/MVP lifecycle (Phase 0 → 8)
**Overall status:** 🟡 In Progress (Phase 0 complete) — see [Project Status](#project-status) below.
**Status last updated:** 2026-07-20

This plan translates the functional spec into the mandatory phase-gated POC workflow.
Each phase below lists: scope pulled from the spec, concrete tasks, artifacts produced,
repo destination, and the gate that must be satisfied before moving to the next phase.
**Do not start a phase until the previous phase's gate is checked off.**

Training/fine-tuning (Phase 2) runs on **Google Colab, T4 GPU**, driven by a single
notebook — see the dedicated [Colab Training Notebook Plan](#colab-training-notebook-plan)
section near the end for its exact structure.

---

## Project Status

Single source of truth for where the project stands. **Update this table at the end of every
working session** — and always when a phase's gate is satisfied.

| Phase | Focus | Status | Started | Completed | Blockers / Notes |
|---|---|---|---|---|---|
| **0** | Problem definition — PRD, TDD, scaffold | 🟢 Complete | 2026-07-20 | 2026-07-20 | PRD + TDD written, repo scaffolded and merged with pre-existing files, `uv sync && uv run pytest` passes (2/2). exFAT drive requires `UV_PROJECT_ENVIRONMENT` outside the mount — see README |
| **1** | Data engineering — dataset built, QC'd, split | 🔴 Not Started | — | — | Unblocked — ready to start |
| **2** | Training — Colab T4 notebook, Rounds 1 & 2 | 🔴 Not Started | — | — | Blocked on Phase 1 gate |
| **3** | Evaluation — test metrics vs Phase 0 targets | 🔴 Not Started | — | — | Blocked on Phase 2 gate |
| **4** | Inference pipeline — 4 input modes + state machine | 🔴 Not Started | — | — | Blocked on Phase 3 gate |
| **5** | REST API — FR-10 endpoints + `/api/stream` | 🔴 Not Started | — | — | Blocked on Phase 4 gate |
| **6** | Angular dashboard — live monitoring + event log | 🔴 Not Started | — | — | Blocked on Phase 5 gate |
| **7** | Testing — functional, accuracy, performance, stress | 🔴 Not Started | — | — | Blocked on Phase 6 gate |
| **8** | Deployment — local demo + docs | 🔴 Not Started | — | — | Blocked on Phase 7 gate |

**Status legend:**

| Symbol | Meaning |
|---|---|
| 🔴 Not Started | No work begun on this phase |
| 🟡 In Progress | Actively being worked; gate not yet satisfied |
| 🔵 Blocked | Started but stalled — the blocker must be named in the Notes column |
| 🟢 Complete | **Gate satisfied and verified** — the only condition that permits starting the next phase |
| ⚪ Waived / Partial | Gate consciously accepted as unmet by the user; the shortfall must be documented in `docs/reports/` |

**Rules for keeping this honest:**

- A phase is 🟢 **Complete only when its gate checklist is fully ticked**, not when the work
  "feels done" — the gate is the definition. Partial completion stays 🟡.
- Never mark a phase 🟢 to unblock the next one. If you need to proceed with an unmet gate,
  mark it ⚪ Waived and record what was skipped and why — that record is what prevents a
  late, expensive surprise.
- Fill the per-phase gate checkboxes (`- [ ]` → `- [x]`) as evidence accumulates; the table
  above is the summary, the gate checkboxes are the detail.
- Each phase section also carries its own **Status** line — update both, or the two drift.

### Status Update Log

Append one dated line per meaningful update — newest at the bottom. This is the project's
narrative record: what moved, what broke, what was decided.

| Date | Update |
|---|---|
| 2026-07-20 | Implementation plan drafted and reviewed against spec v1.1. Four spec gaps identified and resolved in-plan. Phase 2 revised to a self-contained Colab notebook (no training wrapper). All phases 🔴 Not Started. |
| 2026-07-20 | **Phase 0 complete.** PRD (`docs/requirements/PRD.md`) and TDD (`docs/architecture/TDD.md`) written with numeric success criteria and full design decisions (model choice, data pipeline, training deviation, API/`/api/stream` addition, module layout, risks). Repo scaffolded via `scripts/init_cv_project.py` and merged non-destructively with the pre-existing `docs/`, `README.md`, `.gitignore` — no existing files overwritten. `.gitignore` extended with CV-specific rules (data/models/artifacts/outputs, .env). `uv sync && uv run pytest` passes (2/2), with `.venv` relocated outside the repo's exFAT mount (documented in README). Ready to start Phase 1. |

---

## Spec Gaps Identified & How This Plan Resolves Them

A thorough read of the spec surfaced four under-specified points. The spec is internally
consistent for its stated FRs, but these gaps would block a working demo if not resolved
up front, so the plan fills them explicitly (each is revisited in the relevant phase):

1. **No live-video endpoint, but a live annotated view is required.** §8 FR-10 lists only
   `status`, `events`, `events/{id}`, `events/{id}/snapshot`, `health` — none stream video.
   Yet §9 Page 1 requires a *live camera stream with bounding boxes and labels*. The model
   runs server-side, so annotated frames must reach the browser somehow. **Resolution:** add
   an MJPEG streaming endpoint (`GET /api/stream`) in Phase 5, beyond the FR-10 list, that
   yields JPEG-encoded annotated frames. Recorded as an additive decision in the TDD.

2. **API concurrency model is unstated.** Continuous camera inference (FR-1/FR-2) must run
   *while* the API also serves request/response endpoints. **Resolution:** a single
   background inference worker (thread) owns the camera loop and writes to a shared,
   lock-guarded latest-state object (latest annotated frame, per-frame counts, compliance
   state, FPS); endpoints and the stream read from it. Detailed in Phase 5.

3. **Duplicate-suppression must survive detection flicker, without tracking.** §3 excludes
   person tracking, so FR-5/FR-6 are necessarily *presence-based* (one event per continuous
   period where ≥1 `no_helmet` box is visible anywhere in frame — not per-person). A single
   dropped-detection frame would otherwise falsely reset the state and emit a duplicate
   event. **Resolution:** reset requires **N consecutive clear frames** (a grace period),
   not one; plus the §17 cooldown. Detailed in Phase 4. The presence-based semantics and
   their limitation (two simultaneous violators = one event) are documented, since they
   follow directly from tracking being out of scope.

4. **Success criteria are qualitative in the spec.** §14/§19 say "acceptable precision and
   recall for demonstration purposes." **Resolution:** Phase 0 pins numeric thresholds
   (below), to be confirmed with the user before Phase 3 judges against them.

---

## Phase 0 — Problem Definition & Requirements

**Spec sections used:** §1 Overview, §2 Objectives, §3 Scope, §14 NFRs, §15 Assumptions, §19 Success Criteria.
**Status:** 🟢 Complete · *updated 2026-07-20*

### Tasks

1. Write `docs/requirements/PRD.md` using `PRD_TEMPLATE.md`, capturing:
   - Business problem, objectives, stakeholders (from §1–2).
   - Scope in/out table verbatim from spec §3.
   - Technical requirements table:

     | Requirement | Value |
     |---|---|
     | Object classes | `helmet`, `no_helmet` (whole-person box) |
     | Camera type | Mobile phone camera (IP Webcam, MJPEG/HTTP) |
     | Camera resolution | Assume 720p–1080p (mobile default) |
     | Camera angle | Eye-level / handheld, variable |
     | Indoor/Outdoor | Both (construction-site + mobile recordings) |
     | Day/Night | Day / adequate lighting only (assumption §15) |
     | Detection distance | Near-to-mid range, person fully or mostly visible |
     | Object size (px) | Person-scale, not small-object regime |
     | Expected FPS | 15–20 FPS on GPU, 10–15 FPS on CPU (§14) |
     | Latency budget | < 1 second end-to-end (§14) |
     | Accuracy target | See success criteria below |

   - **Numeric success criteria** (spec is qualitative — "acceptable precision/recall
     for demonstration purposes" per §14/§19 — so these must be pinned down explicitly
     since Phase 3 needs numbers to judge against):

     ```
     mAP50 (test set)        ≥ 0.75
     Precision (no_helmet)   ≥ 0.80   (violations must not be missed/over-flagged)
     Recall (no_helmet)      ≥ 0.80
     Inference latency       < 1000 ms end-to-end (< 66 ms model fwd pass for 15 FPS)
     Duplicate-alert rate    0 duplicate events for a single continuous violation (FR-5)
     ```

     Confirm these thresholds with the user before Phase 3 evaluation; adjust if the
     Phase 1 dataset composition suggests they're unrealistic for a `n`-sized model.

2. Write `docs/architecture/TDD.md` using `TDD_TEMPLATE.md`, capturing:
   - Single-model architecture: one YOLOv11n fine-tuned to output `helmet`/`no_helmet`
     directly on full-person boxes (§4) — no separate person detector + association step.
   - Two-phase dataset strategy and two-round training strategy (§6, §7).
   - Alert/event state machine (§13), duplicate-suppression logic (FR-5/FR-6).
   - Storage: SQLite for events, local filesystem for snapshots (§16).
   - Stack table from spec §16 (Python 3.11+, Ultralytics YOLOv11, FastAPI, **Angular 20**,
     CVAT/Label Studio, OpenCV, SQLite).
   - Note: UI target is **Angular**, not the skill's default Streamlit scaffold — record
     this deviation explicitly in the TDD so Phase 6 scaffolds `ui-services/angular/`.
   - Deployment target for Phase 8: local PC / local GPU (no Docker/K8s per exclusions §3).

3. Scaffold the repo:
   ```bash
   python scripts/init_cv_project.py helmet-compliance-detection --path .. --python 3.11
   ```
   Since the project directory and `docs/`, `README.md`, `.gitignore` already exist,
   run the scaffold script pointed at this existing repo root (merge, don't overwrite
   `docs/helmet-compliance-poc-spec.md`), then reconcile: move PRD/TDD into
   `docs/requirements/` and `docs/architecture/`, verify `.gitignore` covers
   `data/`, `ml/models/`, `artifacts/*` per convention.

### Gate → Phase 1
- [x] `docs/requirements/PRD.md` exists with the numeric success-criteria table above.
- [x] `docs/architecture/TDD.md` exists with model/deployment decisions and the Angular deviation noted.
- [x] Repo scaffolded: `ml/`, `scripts/`, `configs/`, `api-services/`, `ui-services/`, `artifacts/`, `outputs/`, `tests/` exist; `uv sync && uv run pytest` passes on the smoke stub (2 passed).

**Note:** the repo's filesystem is exFAT (no symlink support), so `.venv` cannot live in-repo
— `UV_PROJECT_ENVIRONMENT` must point outside the mount (documented in `README.md`). This is
an environment quirk, not a scope change.

---

## Phase 1 — Data Engineering

**Spec sections used:** §6 (all), §11 conceptual structure (`training/scripts` → maps to `scripts/`).
**Environment:** local machine, no GPU.
**Status:** 🔴 Not Started · *updated 2026-07-20*

### 1.1 Dataset Planning
Write `docs/workflow/dataset_plan.md` + `data/metadata/dataset_info.json`:
- Classes: `helmet` (0), `no_helmet` (1) — full-person boxes only, per §6.4/§6.8.
- Two phases: Kaggle bootstrap (§6.2) + mobile recordings (§6.3).
- Targets from §6.7: 1,500–3,000 total images; ≥65/35 class balance; 5–10% background
  negatives; Phase 2 domain share 30–40%.
- Edge cases to cover (§6.3, §6.4): helmet carried in hand, person facing away, partial
  occlusion, multi-person scenes, truncated persons at frame edge.

### 1.2 Data Collection

**Phase 1 — Kaggle bootstrap (§6.2):**
- Download **"Safety Helmet and Reflective Jacket"** (Kaggle `niravnaik`) into `data/raw/kaggle_helmet/`.
- Select a diverse subset of 1,000–1,500 images (script: `scripts/data_collection/select_kaggle_subset.py`) — sample across the original train/test/val split proportionally, not just from train.

**Phase 2 — Mobile camera recordings (§6.3):**
- Record 10–15 clips (1–2 min each) with the same camera/phone used for inference: people walking in/out of frame, with/without helmets, varying distance/angle/lighting, hard cases (helmet in hand, facing away, occlusion), single- and multi-person scenes.
- Store raw video in `data/raw/mobile_recordings/`, named by session date (e.g. `2026-07-22_session1_clip01.mp4`) so provenance is traceable to `data/README.md`.

### 1.3 Semi-Automated Relabeling Pipeline (§6.2, the core conversion module)

Build as a **reusable library module + CLI**, not a one-off script — spec explicitly requires this so it can be reapplied to other public sources (e.g. SHWD later):

- `ml/preprocessing/relabel_person_boxes.py` (library logic):
  1. Run pretrained `yolo11n.pt` (COCO) on each image, keep class-0 (`person`) detections with confidence ≥ 0.4.
  2. For each person box, check whether an **original-Kaggle-label `safety_helmet` box** (from the source annotation file, not from the detector) has its center inside the upper ~30% of the person box height → label `helmet`; else `no_helmet`. The module therefore takes two inputs per image: the source image (for person detection) and the source YOLO label file (for the `safety_helmet`/`reflective_jacket` boxes).
  3. Discard all `reflective_jacket` annotations.
  4. Write YOLO-format label files (auto-generated, pre-human-review) to `data/interim/auto_labels/`.
- `scripts/annotation/relabel_cli.py` — thin CLI wrapping the module: `--input-images --input-labels --output --conf-threshold --helmet-zone-fraction`.
- `ml/tests/test_relabel_person_boxes.py` — unit tests: box-in-zone geometry (helmet center inside/outside upper 30%), no-person-box case, multiple helmets per person, confidence filtering.

### 1.4 Human Review Pass
- Import auto-generated labels into **CVAT**, run a human review pass fixing occlusions, overlapping boxes, and helmet-in-hand mislabels (§6.2).
- Export corrected YOLO labels to `data/interim/reviewed_labels/kaggle/`.

### 1.5 Frame Extraction (Phase 2 videos)
- `scripts/preprocessing/extract_frames.py`: every 5th frame for high-movement clips, every 10th frame for low-movement clips (§6.3) → `data/interim/extracted_frames/<session>/`.

### 1.6 Annotation (Phase 2)
- Annotate in CVAT with video interpolation: label every ~10th frame, interpolate, review all interpolated frames (§6.3) → export YOLO labels to `data/interim/reviewed_labels/mobile/`.
- Apply the annotation policy table from §6.4 uniformly across both sources (helmet-in-hand → `no_helmet`; facing-away-with-helmet → `helmet`; truncation rule).

### 1.7 Background Negatives (§6.5)
- Curate 5–10% background-only images (empty `.txt` label files, zero classes added) — hard negatives preferred: unattended helmets on surfaces, hi-vis on hooks, mannequins, posters with people, deployment-scene machinery.
- `scripts/validation/check_dataset_scan.py`: after assembly, parse the Ultralytics dataset-scan log line (`... images, N backgrounds, 0 corrupt`) and assert `N` matches the expected background count — catches tools that silently drop unlabeled images.

### 1.8 Class Balance Audit & Supplementing (§6.2)
- `scripts/validation/class_balance_audit.py`: count `helmet` vs `no_helmet` boxes across the assembled Phase-1 subset.
- If `no_helmet` is scarce (expected, since the source dataset skews compliant): harvest `head` (unhelmeted) class images from **SHWD**, run through the same `relabel_person_boxes` module, until balance is no worse than 65/35.

### 1.9 Annotation QC & Dataset Validation (Phase 1 & 1.5 of workflow)
- `scripts/validation/qc_annotations.py`: spot-check-free systematic checks — wrong labels (sample cross-check against source), missing labels, invalid/degenerate boxes, duplicate annotations.
- `scripts/validation/validate_dataset.py`: corrupted image files, duplicate images (perceptual hash), missing label pairs, wrong/zero image dimensions.
- Results recorded in `data/metadata/statistics.csv` (per-class counts, background count, per-split counts).

### 1.10 Dataset Split (§6.6)
- **Phase 1 (Kaggle):** keep the dataset's original train/val/test boundaries — do not reshuffle.
- **Phase 2 (mobile):** split **by source video** — every frame from one clip goes entirely into one split. Implement in `scripts/dataset_split/split_by_video.py`.
- Commit split file lists (image filename → split) to `data/metadata/splits/` (small, reproducible).
- Assemble final structure into `data/processed/{images,labels}/{train,val,test}/` matching §6.8:
  ```
  data/processed/
  ├── images/{train,val,test}/
  ├── labels/{train,val,test}/
  └── dataset.yaml        # nc: 2, names: {0: helmet, 1: no_helmet}
  ```
- `configs/data.yaml` references this same `dataset.yaml` path plus split ratios/provenance pointers.

### 1.11 Dataset Provenance & Versioning (§6.9)
- Write `data/README.md`: Kaggle dataset URL + version, SHWD source (if used), recording session dates, CVAT project/labeling-tool version, conversion script git commit, annotation policy version, known auto-conversion error patterns found during review.
- **Version the dataset outside git** (datasets are gitignored): tag the assembled `data/processed/` as `helmet-dataset-v1` (Phase-1-only) and `helmet-dataset-v2` (combined) and archive each — zip to Google Drive is sufficient for this POC. Record the version string in `data/metadata/dataset_info.json` so each trained model's `metadata.json` (Phase 3) can name the exact dataset version it trained on, per the skill's Model Management convention. The two dataset versions correspond to the two training rounds.

### Gate → Phase 2
- [ ] `data/processed/{images,labels}/{train,val,test}/` populated, `dataset.yaml` with `nc: 2`.
- [ ] QC + validation scripts run clean (0 corrupt, expected background count, no missing pairs).
- [ ] Class balance ≥ 65/35, background negatives 5–10%, Phase-2 domain share 30–40%, total 1,500–3,000 images — confirmed via `data/metadata/statistics.csv`.
- [ ] `data/metadata/` (dataset_info.json, class_names.txt, statistics.csv, split lists) and `data/README.md` committed.
- [ ] Relabeling module has unit tests passing (`ml/tests/test_relabel_person_boxes.py`).

---

## Phase 2 — Model Training (Colab, T4 GPU)

**Spec sections used:** §7 Model Training, §16 stack.
**Status:** 🔴 Not Started · *updated 2026-07-20* · Round 1: 🔴 · Round 2: 🔴
**Environment:** Google Colab, T4 GPU. **Everything in this phase happens in one self-contained notebook** — there is no `ml/training/train.py` wrapper and no local CPU smoke test. The dataset is uploaded to Google Drive **manually** (as `train/`, `val/`, `test/` folders); the notebook mounts Drive and trains directly against it.

> **Deviation from the skill's conventions, deliberate and recorded in the TDD:** the skill
> prescribes a config-driven `ml/training/train.py` with hyperparameters in
> `configs/training.yaml`. For this POC, training lives entirely in the notebook, with
> hyperparameters set in one clearly-marked config cell so the run is still readable and
> reproducible. Trade-off accepted: training is not re-runnable from the CLI, so the
> notebook + its saved `args.yaml` (Ultralytics writes this into the run directory) become
> the record of what produced each model. Copy that `args.yaml` alongside the weights when
> saving, so Phase 3's `metadata.json` can cite the exact hyperparameters used.

### 2.1 Prerequisite — dataset on Drive
Upload the Phase-1 output (`data/processed/`) to Google Drive manually, preserving the structure:

```text
MyDrive/helmet_dataset/
├── images/{train,val,test}/
├── labels/{train,val,test}/
└── dataset.yaml          # nc: 2, names: {0: helmet, 1: no_helmet}
```

`dataset.yaml`'s `path:` must point at the **Drive mount path** as seen from Colab
(`/content/drive/MyDrive/helmet_dataset`), not the local machine path — the single most
common cause of "0 images found" on the first run.

### 2.2 Round 1 — Phase 1 dataset only
- Fine-tune `yolo11n.pt` on the Kaggle-derived Phase-1 dataset.
- Purpose: validate the full pipeline (conversion → training → evaluation → export → inference) end to end. Expect mediocre live-camera accuracy — acceptable per §6.2's expectation note.
- Save `best.pt`/`last.pt` + `results.csv` + `args.yaml` to Drive, then down into `artifacts/checkpoints/round1/`.

### 2.3 Round 2 — Combined Phase 1 + Phase 2 dataset
- Re-upload the combined dataset to Drive (or add the Phase-2 frames into the same folders and re-run), then re-run the same notebook end to end.
- Start from `yolo11n.pt` again, or continue from Round 1 weights — try both, keep whichever scores better on the test split.
- This produces the final demo model. Save to `artifacts/checkpoints/round2/`.

**Gate → Phase 3:** both rounds complete without loss anomalies (sane, decreasing loss curves); Round-2 `best.pt` + `last.pt` + `results.csv` + `args.yaml` + test-split metrics saved off the ephemeral Colab VM into Drive and `artifacts/`.

*(See [Colab Training Notebook Plan](#colab-training-notebook-plan) below for the notebook's exact cell structure — it covers both rounds by re-running with the updated dataset.)*

---

## Phase 3 — Model Evaluation

**Spec sections used:** §7 output classes, §14 accuracy NFR, §19 success criteria.
**Status:** 🔴 Not Started · *updated 2026-07-20*

- **Test-split metrics come from the Phase 2 notebook** (step 4 of its cell structure — `model.val(split="test")`), which produces precision, recall, mAP50, mAP50-95, per-class breakdown, confusion matrix, and PR curve. Phase 3 does **not** re-run them; it downloads the Ultralytics run directory from Drive and consumes those outputs — copy the plots into `outputs/training/{confusion_matrix,PR_curve,metrics}/` and the loss curves from `results.csv`.
- `notebooks/04_error_analysis.ipynb`: inspect actual failures — false positives, false negatives, category breakdown (small/occluded/hand-carried-helmet/facing-away). This directly targets the annotation-policy edge cases from §6.4, and is the one piece of evaluation that is genuinely separate from the training notebook.
- Compare against the Phase 0 numeric targets. If unmet, iterate in order: more Phase-2 data → annotation fixes on flagged error categories → augmentation tuning → hyperparameter tuning → (only then) step up to `yolo11s`. Each iteration means re-uploading the corrected dataset to Drive and re-running the Phase 2 notebook.
- Promote the winning run: copy `best.pt`/`last.pt` to `ml/models/`; write `artifacts/experiment_results/<version>/metadata.json` (dataset version from §1.11, hyperparameters taken from the run's saved `args.yaml`, test-set metrics, export formats, git commit) using `assets/templates/model_metadata.example.json`.
- Write the human-readable report to `docs/reports/evaluation_v<N>.md`.

**Gate → Phase 4:** Phase 0 success criteria met on the test set, or explicitly waived by the user with the shortfall documented in `docs/reports/`.

---

## Phase 4 — Inference Pipeline

**Spec sections used:** §5 workflow, §8 FR-1–FR-9, §10 event lifecycle, §13 alert state machine.
**Status:** 🔴 Not Started · *updated 2026-07-20*

- `ml/inference/predictor.py`: load `ml/models/best.pt`, run inference on a single frame → list of `(box, class, confidence)`.
- Support all four input modes in `ml/inference/`: image, video, webcam, and the target mode for this POC — **MJPEG/HTTP mobile camera stream** (FR-1, e.g. `http://192.168.x.x:8080/video`) via OpenCV `VideoCapture`.
- `ml/postprocessing/compliance_state.py` — implements the FR-4/FR-5/FR-6 state machine from §13.
  Because person tracking is out of scope (§3), the semantics are **presence-based, not
  per-person**: one event per continuous period during which at least one `no_helmet` box is
  visible *anywhere* in the frame. (Consequence, documented for the demo: two people who are
  both non-compliant at the same time produce a single event, not two — acceptable per the
  spec's frame-level FR-4 wording "one or more people without helmets appear.")
  - States: `NO_VIOLATION` / `VIOLATION_ACTIVE`.
  - Transition to `VIOLATION_ACTIVE` + emit one event on first frame with a `no_helmet`
    detection while in `NO_VIOLATION` (subject to the confidence threshold, so a low-confidence
    flicker does not trigger a spurious event).
  - While `VIOLATION_ACTIVE` and a `no_helmet` person remains visible, suppress further events (FR-5).
  - Transition back to `NO_VIOLATION` only after **N consecutive frames with no `no_helmet`
    detection** (a configurable grace period, e.g. ~15 frames ≈ 1 s at 15 FPS) — **not** a
    single clear frame. This is the key robustness fix: without a grace period, one dropped
    detection frame would falsely reset the state and let the very next frame emit a duplicate
    event for the same continuous violation, defeating FR-5. After reset, the next violation
    generates a new event (FR-6).
  - Configurable alert cooldown (5–10s, §17 enhancement #6) layered on top as a minimum spacing
    between successive events — read with the grace-period length from `configs/inference.yaml`.
- `ml/postprocessing/evidence.py` — FR-7: on violation, render full frame + boxes + class labels + burned-in timestamp overlay (§17 #7), save annotated image; also save the original unannotated frame separately (§17 #10) to `outputs/inference/images/` (dev) / snapshot storage path (service).
- Confidence threshold / IoU / NMS from `configs/inference.yaml`.
- `ml/tests/test_compliance_state.py`: unit tests for the state machine — appear → single event → stay visible → no duplicate → leave → reset → reappear → new event (mirrors the FR-5 example table exactly). Plus the flicker case: a single dropped-detection frame mid-violation must **not** reset the state or emit a second event (grace period holds); only ≥ N consecutive clear frames reset it.

**Gate → Phase 5:** all four modes runnable from CLI against `ml/models/best.pt`; annotated snapshots land in `outputs/inference/images/`; state-machine and postprocessing unit tests pass.

---

## Phase 5 — REST API

**Spec sections used:** §8 FR-10, §12 event data model, §16.
**Status:** 🔴 Not Started · *updated 2026-07-20*

Build in `api-services/` (FastAPI). Endpoints, per spec exactly:

| Endpoint | Spec ref | Behavior |
|---|---|---|
| `GET /api/status` | FR-10 | camera status, total persons, helmet count, no-helmet count, last violation time |
| `GET /api/events` | FR-10 | recent events list |
| `GET /api/events/{id}` | FR-10 | single event detail |
| `GET /api/events/{id}/snapshot` | FR-10 | evidence image file |
| `GET /api/health` | FR-10 | model loaded, version, device |
| `GET /api/stream` | **added — see Spec Gap #1** | `multipart/x-mixed-replace` MJPEG feed of annotated frames for the §9 live view |

- **Concurrency model (Spec Gap #2):** a single **background inference worker** (a thread
  started on FastAPI startup) owns the camera loop: read frame from `CAMERA_URL` → `ml.inference`
  → `ml.postprocessing` (compliance state + evidence) → write results into a shared,
  lock-guarded `LiveState` object (latest annotated JPEG, per-frame counts, compliance state,
  rolling FPS, camera-connected flag). All endpoints read from `LiveState` and never touch the
  camera or model directly — `/api/status` reads counts/state, `/api/stream` yields the latest
  annotated JPEG. This keeps the model off the request path (endpoints stay fast) and gives one
  authoritative place for the camera-disconnect flag that `/api/status` and Phase 7 stress tests use.
- `api-services/app/services/`: orchestrates `ml.inference` + `ml.postprocessing`; runs continuously against `CAMERA_URL` from `.env` (no stream-control endpoints — out of scope per §3). Event writes (snapshot + SQLite row) happen inside the worker when `compliance_state` emits an event.
- Event storage: SQLite via `api-services/app/services/event_store.py`, schema mirroring §12 exactly (`eventId`, `cameraId`, `eventType`, `detection`, `timestamp`, `snapshot`). Event IDs formatted `EVT0001`-style (FR-9 example); the ID counter is derived from the current max row so IDs survive an API restart.
- Snapshot storage: local filesystem path from `configs/api.yaml` / `.env`.
- Camera-disconnect handling: the worker retries `VideoCapture` on failure with backoff, sets `LiveState.camera_connected = False`, and logs a `WARNING` per FR-1/§14 (mobile IP-webcam feeds drop frequently) — so the dashboard's connection indicator (§17 #3) reflects reality rather than freezing on the last frame.
- `api-services/config/.env`: `CAMERA_URL`, `API_HOST`, `API_PORT`; `.env.example` committed.
- Optional (§16): a Server-Sent Events endpoint pushing new-event/status updates to the dashboard (alternative to polling `/api/status`) — nice-to-have, not required by FR-10.

**Gate → Phase 6:** all FR-10 endpoints plus `/api/stream` covered by `api-services/tests/`; `/api/health` reports the promoted model version; a full violation cycle (frame → event → snapshot → SQLite row) verified against a recorded test clip fed through the worker in place of a live camera.

---

## Phase 6 — Angular Dashboard

**Spec sections used:** §9 UI, §17 enhancements.
**Status:** 🔴 Not Started · *updated 2026-07-20*

In `ui-services/angular/` (spec requires Angular 20, not the skill's default Streamlit — noted in the TDD deviation from Phase 0).

**Page 1 — Live Monitoring:**
- Live camera view = an `<img>` bound to `GET /api/stream` (the MJPEG feed of server-side annotated frames). Boxes/labels are drawn server-side into the frames, so the browser doesn't re-run detection — it just displays the stream.
- Boxes + class labels appear in-stream (`Helmet ✔` green box, `No Helmet ✖` red box — §17 #8/#9), rendered by `ml/postprocessing/evidence.py`-style drawing in the worker; confidence score per detection (§17 #1) burned into the label.
- Live FPS counter (§17 #2) and camera connection status (§17 #3) polled from `GET /api/status` (which reads `LiveState`).
- Stats panel: total persons, helmet count, no-helmet count, total violations, last violation time (§17 #4) — from `GET /api/status`.
- Latest-alert banner: `⚠ Helmet Violation Detected` + timestamp.

**Page 2 — Event Log:**
- Table: time / event / snapshot-link, sourced from `GET /api/events`.
- "View" opens the saved evidence image (`GET /api/events/{id}/snapshot`).
- Optional: snapshot gallery view (§17 #5).

- `ui-services/angular/src/app/services/`: Angular services wrapping the REST calls to `api-services`; the UI never talks to the model directly.

**Gate → Phase 7:** a user can open the dashboard, see the live feed with boxes/labels, trigger a violation (no-helmet person in frame) and see the alert banner + a new row appear in the event log with a viewable snapshot — end to end through the API.

---

## Phase 7 — Testing

**Spec sections used:** §14 NFRs (drives performance targets).
**Status:** 🔴 Not Started · *updated 2026-07-20*

- **Functional** (`tests/end_to_end/`, `api-services/tests/`, `ui-services/tests/`): every FR-1–FR-10 behavior exercised — duplicate-alert suppression (FR-5) and reset (FR-6) explicitly, since these are the easiest to regress silently.
- **Accuracy validation**: re-run Phase 3 test-set evaluation through the deployed API (not the bare model) to catch preprocessing drift between notebook and service code.
- **Performance** (`tests/performance/`): measure FPS and end-to-end latency against the §14 targets (15–20 FPS GPU / 10–15 FPS CPU, <1s latency) on the actual target hardware; record in `docs/reports/` and `artifacts/experiment_results/`.
- **Stress**: long-running stream stability, camera-disconnect/reconnect recovery (mobile IP-webcam streams drop often — worth explicit coverage even though not called out in spec).

**Gate → Phase 8:** all four categories run with results in `docs/reports/`; failures fixed or explicitly accepted.

---

## Phase 8 — Deployment

**Spec sections used:** §3 exclusions (no Docker/K8s/prod monitoring for POC).
**Status:** 🔴 Not Started · *updated 2026-07-20*

- Target: **local PC / local GPU workstation** demo deployment (per exclusions, no containerization required for the POC, but a `docker/` setup can still be prepared as a stretch goal since the skill scaffold includes it).
- `docs/deployment/local.md`: exact steps to run `api-services` + `ui-services/angular` + camera against a fresh clone (`uv sync`, `.env` setup, `ng serve` / build, model path).
- Live demo checklist: camera reachable, model loaded, dashboard reachable, one live no-helmet trigger produces an event end to end.

---

## Colab Training Notebook Plan

Single self-contained notebook: `notebooks/02_training.ipynb`, run on **Google Colab with a
T4 GPU runtime** (`Runtime → Change runtime type → T4 GPU`). No repo clone, no external
training module — the notebook is the whole training pipeline. Re-run it as-is for Round 2
once the combined dataset is on Drive.

**Cell structure, in order:**

**0. Setup** *(two short cells, before the five main steps)*
   - `!nvidia-smi` — confirm a T4 is attached before anything else.
   - `!pip install -q ultralytics` — pin the version (e.g. `ultralytics==8.3.x`) so Round 1
     and Round 2 train on identical code; an unpinned install can silently change defaults
     between sessions and make the two rounds incomparable.

**1. Load dataset (from Google Drive)**
   - Mount Drive: `from google.colab import drive; drive.mount('/content/drive')`.
   - Point at the manually-uploaded folders:
     `DATASET = '/content/drive/MyDrive/helmet_dataset'` with `images/{train,val,test}/`
     and `labels/{train,val,test}/`.
   - Print `dataset.yaml` and assert it resolves: `nc == 2`, names `['helmet','no_helmet']`,
     and `path:` pointing at the Drive mount path.
   - Sanity-count files per split (`train`/`val`/`test` image and label counts) and display
     2–3 sample images with their boxes drawn. This costs seconds and catches the two
     failure modes that otherwise waste a whole GPU run: wrong paths (0 images found) and
     image/label misalignment.
   - *Optional but recommended:* copy the dataset from Drive to local Colab disk
     (`!cp -r $DATASET /content/dataset`) — Drive-mounted I/O is slow and becomes the
     training bottleneck on a T4; a few thousand images copy in well under a minute.

**2. Load pretrained YOLOv11 model**
   - `from ultralytics import YOLO; model = YOLO('yolo11n.pt')` — pretrained COCO weights,
     the §7 base model. Downloads automatically on first call.
   - Transfer learning, never from scratch.

**3. Train the model + track epochs and validation**
   - One clearly-marked **config cell** holding all hyperparameters as plain variables
     (`EPOCHS`, `IMGSZ=640`, `BATCH=16`, `OPTIMIZER`, `LR0`, `PATIENCE`, augmentation
     flags) — grouped in one place so the run is readable and reproducible, and printed
     before training so the output log records exactly what was used.
   - Augmentation choices for this domain: horizontal flip yes, HSV yes, mosaic yes;
     **no vertical flip** (people are always upright); keep rotation/perspective mild
     (handheld mobile camera, not top-down CCTV).
   - `results = model.train(data=f'{DATASET}/dataset.yaml', epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, ...)`.
   - **Epoch tracking is built in:** Ultralytics prints per-epoch box/cls/dfl loss plus
     val precision/recall/mAP50/mAP50-95 as it runs, and validates every epoch
     automatically — no extra callback needed. Watch that loss decreases and val mAP rises.
   - After training, plot the curves from the run's `results.csv`
     (`runs/detect/train/results.csv`): losses and mAP50 / mAP50-95 over epochs — the
     record that the run was healthy (Phase 2's gate).

**4. Evaluate on the test data**
   - `metrics = model.val(data=f'{DATASET}/dataset.yaml', split='test')` — the **held-out
     test split**, not val. This is the number Phase 3 judges against the Phase 0 success
     criteria, so it must be the test split.
   - Print overall and **per-class** precision / recall / mAP50 / mAP50-95 — `helmet` and
     `no_helmet` separately, since the classes are imbalanced and `no_helmet` recall is the
     metric the whole alerting feature depends on.
   - Ultralytics writes the confusion matrix and PR curve into the run directory — these
     are the plots Phase 3 collects into `outputs/training/`.
   - Visualize predictions on a handful of test images (predicted vs ground truth) as a
     qualitative check alongside the aggregate numbers.

**5. Save the fine-tuned model**
   - **Do this immediately after training completes** — Colab VMs are ephemeral and a
     disconnect loses everything on local disk.
   - Copy from `runs/detect/train/` to Drive: `best.pt`, `last.pt`, `results.csv`,
     `args.yaml` (the resolved hyperparameters — this is what Phase 3's `metadata.json`
     cites), and the generated plots. Name by round, e.g.
     `MyDrive/helmet_models/round2/`.
   - Optionally `model.export(format='onnx')` for the §5 "Export Best Model" step, saved
     alongside the weights.
   - Final cell: note to download `best.pt` + `args.yaml` + `results.csv` + metrics locally
     into `artifacts/checkpoints/round<N>/`, from where Phase 3 promotes the winner into
     `ml/models/`.

**Colab-specific notes:**
- T4 has 16 GB VRAM — `yolo11n` at imgsz 640 and batch 16–32 fits comfortably. If you hit
  OOM (unlikely at this size), halve `BATCH` before touching `IMGSZ`.
- Free-tier sessions disconnect after ~90 min idle / ~12 h wall time. Saving to Drive in
  step 5 is **mandatory, not optional** — and if training many epochs, re-run the save cell
  periodically rather than only at the very end.
- Set `PATIENCE` (early stopping) so a run that has plateaued stops instead of burning the
  session's remaining GPU quota.
- Both rounds use this same notebook unchanged; only the Drive dataset contents differ
  (Phase-1-only for Round 1, combined for Round 2). Keep a copy of each round's executed
  notebook (with outputs) alongside its weights — that saved output *is* the training log.

---

## Deliverables Checklist (tracked against README, per skill convention)

The POC is **done only when all six exist**. Tick these alongside the
[Project Status](#project-status) table — this checklist answers "are we done?", the status
table answers "where are we?".

- [ ] Trained model — `ml/models/best.pt` + `artifacts/experiment_results/<version>/metadata.json` *(Phase 3)*
- [ ] REST API — Phase 5 endpoints + `/api/stream`, tested *(Phase 5)*
- [ ] Angular dashboard — Phase 6 UI (both pages) *(Phase 6)*
- [ ] Live camera demo — mobile MJPEG stream, end to end *(Phase 6/8)*
- [ ] Documentation — README, PRD, TDD, deployment guide *(Phases 0 & 8)*
- [ ] Accuracy report — `docs/reports/`, metrics vs Phase 0 success criteria *(Phase 3)*
