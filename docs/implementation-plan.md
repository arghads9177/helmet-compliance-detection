# Helmet Compliance Detection (POC) — Implementation Plan

**Source spec:** `docs/helmet-compliance-poc-spec.md` (v1.1)
**Workflow followed:** cv-project-engineering skill, Level-1 POC/MVP lifecycle (Phase 0 → 8)
**Overall status:** 🟢 Phase 0 & 1 complete; Phase 2 Round 2 (`helmet-dataset-v4`) trained and gate satisfied; Phase 3 head-reliance gate passed and model promoted as **final** (first version clearing all PRD §2 targets); Phase 4, 5, and 7 re-verified live against v4 (Phase 6 deliberately not — API contract unchanged); **Phase 8 gate satisfied — POC deployment-complete.** See [Project Status](#project-status) below.
**Status last updated:** 2026-07-31 (Phase 8 deployment complete: local deployment guide, live camera source control, OpenVINO CPU speedup)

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
| **1** | Data engineering — dataset built, QC'd, split | 🟢 Complete for `v2`/`v3`/`v4` | 2026-07-20 | 2026-07-29 | Restarted 2026-07-22 on a new source (GitHub/SHWD subset, 646 images) after the user rejected the Kaggle auto-labeled build. `helmet-dataset-v2`: validated, deduplicated, human-reviewed in Label Studio (646/646), QC clean, split 516/65/65. Class balance 57.7/42.3 (target met); background negatives 0.9% and Phase-2 domain share 0% remain below target — carried into Phase 2 as known gaps, not blockers. Superseded at head level by `helmet-dataset-v3` (2026-07-28, see `.claude/feature-specs/head-level-reannotation.md`). Round 2 (mobile-camera track) complete 2026-07-29: 13 real clips → 508 reviewed frames → combined with `v3` into **`helmet-dataset-v4`** (1,054 images after session-pinning and background-balancing fixes; mobile-domain share 39%). See Status Update Log below and `docs/workflow/dataset_plan.md` §Round 2 |
| **2** | Training — Colab T4 notebook, Rounds 1 & 2 | 🟢 Complete | 2026-07-23 | 2026-07-30 | Round 1 trained on `helmet-dataset-v2` (100 epochs, T4): test mAP50 **0.893**, mAP50-95 **0.692**; `no_helmet` precision **0.911** / recall **0.7905**. Checkpoints downloaded to `artifacts/checkpoints/round1/`. Superseded by `v3` (head-level re-annotation, promoted 2026-07-28), then by **`v4`** (`helmet-dataset-v4` = v3 + Round 2 mobile data, 100 epochs, `img_size 960`, warm-started from v3's weights): test mAP50 **0.9247**, mAP50-95 **0.6305**; `no_helmet` precision **0.9510** / recall **0.8353**. Checkpoints at `artifacts/checkpoints/v4/` |
| **3** | Evaluation — test metrics vs Phase 0 targets | 🟢 Complete | 2026-07-24 | 2026-07-30 | Round 1 evaluated against PRD §2 targets: mAP50 0.893 ✅, `no_helmet` precision 0.911 ✅, `no_helmet` recall 0.7905 ❌ (0.0095 under) — gate waived, promoted **provisional**. `v4` evaluated 2026-07-30: mAP50 0.9247 ✅, `no_helmet` precision 0.9510 ✅, `no_helmet` recall 0.8353 ✅ — **first version to clear all three targets**. Head-reliance gate also passed (0% class-unchanged, `docs/reports/head_reliance_v4.md`). Promoted `ml/models/best.pt` as **final** (`artifacts/experiment_results/v4/metadata.json`). `evaluate_model.py`'s own report/plot generation was skipped for both `v3` and `v4` — it only supports `--round N`, not `--version`, a gap carried since `v3` and not yet fixed |
| **4** | Inference pipeline — 4 input modes + state machine | 🟢 Complete, re-verified against `v4` | 2026-07-24 | 2026-07-30 | All four modes (image/video/webcam/stream) runnable via `scripts/inference/run_inference.py` against `ml/models/best.pt`; FR-4/5/6 compliance state machine + FR-7 evidence snapshots wired in for video/webcam/stream. 15 new tests, `uv run pytest` 86/86. Re-verified 2026-07-30 against `v4`: `test_inference_pipeline.py` re-ran against the live `v4` weights as part of the full suite; image mode manually run against a real `v4` test image; video mode manually run against a real hardhat clip (`video_12.mp4`, 30 frames) — 0 violation events, confirmed *correctly* compliant (not silent model failure) by a direct per-frame check showing `helmet` detected at 0.79-0.86 confidence throughout. Webcam/stream not re-verified live, same carried-forward no-hardware caveat. Full detail: `docs/reports/testing_v4.md` |
| **5** | REST API — FR-10 endpoints + `/api/stream` | 🟢 Complete, re-verified against `v4` | 2026-07-24 | 2026-07-30 | Background worker + `LiveState` + SQLite `EventStore` + all 6 endpoints; 27 new tests, `uv run pytest` 98/98. Re-verified 2026-07-30: `test_functional.py` passed against `v4` via `TestClient`; the real service was also started standalone (`uvicorn main:app`) and hit live — `GET /api/health` returned `model_version: "v4"`, `model_loaded: true`. Full detail: `docs/reports/testing_v4.md` |
| **6** | Angular dashboard — live monitoring + event log | 🟢 Complete | 2026-07-24 | 2026-07-24 | Both pages built and manually verified end to end against the live API (no camera in this dev environment, so a synthetic event was inserted to exercise the event log/snapshot path — see Phase 6 section). **Not re-verified against `v4`** (2026-07-30) — deliberate: the dashboard only consumes the API's JSON contract, unchanged between `v3`/`v4`, so a model swap gives no reason to expect a different result; recorded as a scope decision in `docs/reports/testing_v4.md` §3, not an oversight |
| **7** | Testing — functional, accuracy, performance, stress | 🟢 Complete, re-verified against `v4` | 2026-07-24 | 2026-07-30 | All four categories run against the provisional Round 1 model; `uv run pytest` 114/114, `ng test` 11/11; results in `docs/reports/testing_round1.md`. Deployed-path accuracy validation notably clears the `no_helmet` recall target Phase 3's bare model narrowly missed. Re-verified 2026-07-30 against `v4`: deployed-accuracy check clears target (`no_helmet` precision 0.9222 ✅, recall 0.8280 ✅, `docs/reports/accuracy_validation_v4.md`); `test_latency.py` auto-detects the promoted version and wrote `docs/reports/performance_v4.md` — mean latency **257.1 ms** (vs v3's ~586 ms), well under the <1000 ms budget ✅; stress suite (model-version-agnostic) still passing. Consolidated in `docs/reports/testing_v4.md`. `ng test` not re-run (Phase 6 unaffected, see above) |
| **8** | Deployment — local demo + docs | 🟢 Complete | 2026-07-24 | 2026-07-31 | `deployment/local/{start,stop}.sh` built and iterated 2026-07-24/25 against a real mobile IP-Webcam stream (FPS/threshold/buffering tuning); live camera source control (connect/disconnect from the dashboard, no `.env` restart needed) built and used to run the demo live for a full week — 40 real `no_helmet` violation events recorded end to end with real snapshots (`outputs/events.db`, `outputs/inference/images/`) as of 2026-07-31. OpenVINO CPU export (`ml/models/best_openvino_model/`, via `promote_model.py`) cut per-frame latency ~3x, which is what made a usable live FPS possible on this CPU-only dev machine. `docs/deployment/local.md` written this session, consolidating what was previously undocumented tribal knowledge in commit messages. One stale test fixed (`test_stress.py` snapshot field-set assertion, missed when `camera_url` was added to `LiveState`). |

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
| 2026-07-20 | **Phase 1 partially complete — automatable portion built and run end-to-end.** Added `ultralytics`, `opencv-python-headless`, `pillow`, `imagehash` via `uv add`; requirements.txt re-exported. Built `ml/preprocessing/relabel_person_boxes.py` (person-box/helmet-zone geometry, reusable per spec §6.2) with 20 passing unit tests (`ml/tests/test_relabel_person_boxes.py`), plus `scripts/annotation/relabel_cli.py`, `scripts/data_collection/select_kaggle_subset.py`, `scripts/validation/{validate_dataset,qc_annotations,class_balance_audit,check_dataset_scan}.py`, `scripts/dataset_split/{assemble_kaggle_dataset,split_by_video}.py`, `scripts/preprocessing/extract_frames.py`. Ran the full pipeline against the pre-existing `data/raw/kaggle_helmet/` (Kaggle "Safety Helmet and Reflective Jacket"): selected a proportional 1,200-image subset (seed 42), relabeled with `yolo11n.pt` person detection (conf ≥ 0.4) against source helmet boxes, assembled into `data/processed/images\|labels/{train,val,test}/` preserving Kaggle's original split boundaries, tagged `helmet-dataset-v1` in `data/metadata/dataset_info.json`. Found and fixed a real bug during QC (person boxes slightly exceeding image bounds near edges — added `clip_box`, covered by new tests). **Gate not satisfied — two items are genuinely out of this session's reach and are called out explicitly rather than faked:** (1) the CVAT human-review pass over the auto-generated labels was not performed (interactive tool, needs a human); (2) Phase 2 mobile-camera recordings were not made (needs a physical camera session) — so domain share is 0% against the 30-40% target. Measured against the Phase 1 gate: class balance 67.1/32.9 (target ≥65/35 — misses by ~2pp), background-negative rate 34.4% (target 5-10%, likely person-detector misses on close-cropped source images — flagged as a data-quality issue, not a curation choice), one cross-split duplicate image inherited from the Kaggle source itself (documented, not fixed, since spec §6.6 forbids reshuffling Kaggle's original splits). Full detail in `data/README.md` and `data/metadata/dataset_info.json` → `known_issues`. This dataset is enough to run a Phase 2 **Round 1** pipeline-validation training pass (per spec §6.2's "mediocre accuracy is acceptable" expectation) but not the final Round 2 demo model. `uv run pytest` passes (22/22: 20 new + 2 prior stubs). |
| 2026-07-22 | **Phase 1 restarted on a new source dataset (user decision).** After reviewing the Kaggle-derived auto-labels, the user rejected that dataset and supplied ~650 hand-picked images from a public GitHub helmet dataset (SHWD or a derivative — filename families `000000.jpg` / `part2_*` / `PartA_*` / `PartB_*`) in `data/raw/images/`. **Removed:** `data/raw/kaggle_helmet/` (303 MB), the whole assembled `data/processed/` tree, the Kaggle Label Studio task files, `data/metadata/splits/kaggle_splits.csv`, and the three Kaggle-only entry points (`select_kaggle_subset.py`, `assemble_kaggle_dataset.py`, `relabel_cli.py`). **Added:** `scripts/validation/validate_raw_images.py` (corrupt-file + exact/perceptual duplicate detection with quarantine-or-delete removal), `scripts/annotation/auto_label_persons.py` (person-detection pre-annotation, with an optional VOC/YOLO source-annotation path reusing the existing helmet-zone geometry), `scripts/dataset_split/split_dataset.py` (class-composition-stratified image split + assembly + statistics), `parse_voc_annotation_file` in `ml/preprocessing/relabel_person_boxes.py`, and tests for all three (`tests/integration/test_validate_raw_images.py`, `tests/integration/test_split_dataset.py`, 4 new VOC cases in `ml/tests/`). **Ran:** validation over the 654 stored images → 0 corrupt, 7 duplicate groups (2 exact + 5 near-duplicate, each visually confirmed as the same photo rescaled) → 8 files quarantined to `data/interim/rejected/`, **646 usable**; then pre-annotation over all 646 → `data/interim/auto_labels/` + one Label Studio task file. Because the new source ships **no annotations** with the images, classes are the reviewer's call — every box is pre-set to `no_helmet` and every image is listed in `auto_label_report.json` as lacking a helmet signal. Next: the user's Label Studio review, then `qc_annotations` + `class_balance_audit` + `split_dataset.py` to build `helmet-dataset-v2`. `uv run pytest` passes (52/52). |
| 2026-07-23 | **Phase 1 complete — `helmet-dataset-v2` built and gate satisfied.** The user reviewed all 646 images in Label Studio (project `helmet-review-v2`, id 4) and exported the annotated tasks. Converted via `label_studio_to_yolo.py --require-all-reviewed`: **646/646 tasks reviewed, 0 skipped**. Post-review QC: `qc_annotations.py` clean (0 invalid/degenerate/out-of-range/duplicate/malformed across 646 files, 2,451 boxes); `class_balance_audit.py` → helmet 1,415 / no_helmet 1,036 = **57.7%/42.3%, meets the ≥65/35 target** (better balanced than the rejected v1 Kaggle build). Split via `split_dataset.py` (seed 42, stratified by class composition) → **516/65/65** images, all four strata represented in every split; `validate_dataset.py` clean on all three splits (0 corrupt, 0 missing/orphan labels, 0 duplicate groups). `data/metadata/dataset_info.json` (`status: "built"`) and `data/README.md` updated with final counts. Two spec §6.7 targets remain unmet and are carried forward, not hidden: background negatives 0.9% (6/646, far under 5-10%, since the source is almost entirely people-present) and Phase-2 mobile-recording domain share 0%. **Phase 1 gate is 🟢 satisfied** for this dataset version; Phase 2 Round 1 training can start. Separately, cleaned up two stale Label Studio projects left over from the abandoned Kaggle pipeline (pointing at deleted images) at the user's request. |
| 2026-07-23 | **Phase 2 notebook built.** `notebooks/02_training.ipynb` implements the full cell structure from the Colab Training Notebook Plan: setup (`nvidia-smi`, pinned `ultralytics==8.3.98`), Drive mount + local-disk copy + `dataset.yaml` path rewrite + nc/names assertions + per-split file counts + sample-box visualization, `yolo11n.pt` load, a single hyperparameter config cell (100 epochs, imgsz 640, batch 16, patience 20, hflip/HSV/mosaic on, vflip off, mild rotation/perspective) feeding `model.train()`, loss/mAP curve plots from `results.csv`, `model.val(split='test')` with per-class precision/recall/AP50 plus confusion-matrix/PR-curve display and qualitative prediction samples, and a save-to-Drive cell (`best.pt`/`last.pt`/`results.csv`/`args.yaml`/plots/`test_metrics.json` + optional ONNX export) parameterized by a `ROUND` variable so the same notebook re-runs unchanged for Round 2. **Not yet run** — needs the Phase-1 dataset uploaded to Drive (`MyDrive/helmet_dataset/`, manual step, spec'd in 2.1) and a Colab T4 session; Phase 2 stays 🔴 Not Started until Round 1 actually executes and its outputs are saved. |
| 2026-07-24 | **Phase 2 Round 1 trained.** User ran `notebooks/02_training.ipynb` on Colab (T4) against `helmet-dataset-v2` and downloaded the checkpoint bundle into `artifacts/checkpoints/round1/` (`best.pt`, `last.pt`, `best.onnx`, `results.csv`, `args.yaml`, `test_metrics.json`). 100 epochs, seed 42, no loss anomalies (`train`/`val` losses decrease smoothly together, no NaNs or divergence). Test-split results: mAP50 **0.893**, mAP50-95 **0.692**; `no_helmet` precision **0.911**, recall **0.7905**; `helmet` precision 0.869, recall 0.827. Checked against the PRD §2 targets (mAP50 ≥0.75, `no_helmet` precision/recall ≥0.80): mAP50 and `no_helmet` precision already clear the bar; `no_helmet` recall is 0.0095 under target — expected for a pipeline-validation round trained on a 0%-mobile-domain dataset, not treated as a failure at this stage. Round 2 (combined with mobile recordings) remains blocked on the Phase 1 Round 2 recording session, so the Phase 2 gate is only partially satisfied — recorded as a carried-forward gap, matching how the Phase 1 gate was closed. `docs/implementation-plan.md` Phase 2 section (2.2/2.3, gate note) and the Project Status table updated with these results. |
| 2026-07-24 | **Phase 3 evaluation pipeline built and run against Round 1; model promoted as provisional.** Built round-independent (`--round N`) so Round 2 needs zero code changes: `configs/evaluation.yaml` (PRD §2 targets + error-analysis settings), `ml/evaluation/{targets,error_analysis,metadata}.py` (19 new unit tests, `uv run pytest` 71/71), `scripts/evaluation/{evaluate_model,promote_model}.py`. Deviated from the plan's `notebooks/04_error_analysis.ipynb` in favor of a tested `ml/`+`scripts/` module pair — reasoning recorded in the Phase 3 section, since notebooks are exploration-only by convention and this logic is reusable pipeline logic. Ran `evaluate_model.py --round 1`: mAP50 0.8929 ✅, `no_helmet` precision 0.9113 ✅, `no_helmet` recall 0.7905 ❌ (0.0095 under target); error analysis found 34/65 test images with ≥1 failure (33 FP, 34 FN, 10 misclassifications), plots and `docs/reports/evaluation_round1.md` written. Ran `promote_model.py --round 1 --status provisional`: `ml/models/{best.pt,last.pt,best.onnx}` populated, `artifacts/experiment_results/round1/metadata.json` written with `targets_all_met: false` recorded honestly. Phase 3 gate **waived** for Round 1 (documented above); Phase 4 can proceed against this provisional model. Round 2 evaluation/promotion is the same two commands with `--round 2` once mobile-recording data lands. |
| 2026-07-24 | **Phase 4 inference pipeline built and gate satisfied.** Slice spec in `.claude/feature-specs/phase4-inference-pipeline.md`. Added `ml/inference/predictor.py` (`Detection`, `Predictor.from_config` reading `configs/inference.yaml`), `ml/inference/image.py` (image mode), `ml/inference/video.py` (`iter_frames`/`run_stream` unifying video file, webcam index, and MJPEG/HTTP stream URL through `cv2.VideoCapture`, since all three are the same loop), `ml/postprocessing/compliance_state.py` (FR-4/5/6 `ComplianceStateMachine` — presence-based per TDD §12, grace-period reset so one dropped-detection frame can't flip state or duplicate an event, plus an independent cooldown floor), `ml/postprocessing/evidence.py` (FR-7 annotated + original frame with burned-in timestamp). `configs/inference.yaml` gained `violation_grace_frames` (15), `alert_cooldown_seconds` (7), and an `output` block for the three CLI output directories. Thin CLI at `scripts/inference/run_inference.py` (`image`/`video`/`webcam`/`stream` subcommands) is the only place config is read and `setup_logging()` runs for this phase. 15 new tests: `ml/tests/test_compliance_state.py` (appear → single event → flicker-tolerant → grace-period reset → new event → cooldown, mirroring the FR-5 example table and the spec §13 diagram exactly), `ml/tests/test_evidence.py`, `tests/integration/test_inference_pipeline.py` (real `ml/models/best.pt` for image-mode predict + `run_on_image`; a stub predictor for the `run_stream` wiring test, since a synthetic frame has no person in it and the loop mechanics — not detection accuracy — are what's under test there). `uv run pytest` 86/86 (was 71). Manually ran `run_inference.py image` and `video` against synthetic frames through the real provisional model; `webcam`/`stream` share the same verified `run_stream` code path but weren't run against physical hardware this session. Noted separately: the project's `.venv` (on the exFAT `F9AD-D6C3` mount) had gone stale/broken (empty `.venv/bin`, likely from an unmount) and needed a `uv sync` with `UV_PROJECT_ENVIRONMENT` pointed off-mount to rebuild — consistent with the README's already-documented exFAT/symlink caveat from Phase 0, not a new issue introduced here. |
| 2026-07-24 | **Phase 5 REST API built and gate satisfied.** Slice spec in `.claude/feature-specs/phase5-rest-api.md`. Added `api-services/app/services/{live_state,event_store,inference_worker,model_info}.py` — `LiveState` (lock-guarded shared state), `EventStore` (SQLite, schema mirroring spec §12, `EVT0001`-style IDs derived from `max(id)+1` so a restart can't collide), `InferenceWorker` (background thread owning the camera loop with retry/backoff on open/read failure, per Spec Gap #2), and `process_frame` (predict → state machine → evidence + event storage → `LiveState` update, factored out of the thread loop so it's directly testable without a real camera). All six endpoints wired in `api-services/app/routes/{status,events,health,stream}.py`: `GET /api/status`, `/api/events`, `/api/events/{id}`, `/api/events/{id}/snapshot`, `/api/health` (reports the promoted model's version by reading the newest `artifacts/experiment_results/*/metadata.json`, not hardcoded), and `GET /api/stream` (Spec Gap #1 — MJPEG `multipart/x-mixed-replace` feed of `LiveState`'s latest annotated JPEG). `configs/api.yaml` gained `event_db_path`, `snapshot_dir`, `camera_retry_backoff_seconds`, `camera_max_retries`. `api-services/main.py` now wires everything through a FastAPI `lifespan` (starts/stops the worker, the only place `setup_logging()` runs for this service); the worker only starts if `CAMERA_URL` is set and a promoted model exists, so tests and a camera-less dev run don't require either. Added `fastapi`, `uvicorn`, `pydantic-settings`, `httpx`, `python-multipart` via `uv add` (root `pyproject.toml`/`requirements.txt` and the `api-services`-scoped export both re-generated — the scoped export is identical to root's since the service does its own inference through `ml.inference` and needs the same stack). Added `api-services/tests/` to root `testpaths` plus `--import-mode=importlib` (both `tests/` and `api-services/tests/` are named `tests`, which collided under the default import mode since `api-services` can't itself be a Python package — the hyphen is invalid; removed `api-services/tests/__init__.py` accordingly). 27 new tests: `api-services/tests/test_{status,events,health,stream}.py` (`TestClient` against a stub `LiveState`/isolated `EventStore`, no camera/model in the loop — the always-infinite `/api/stream` generator is tested as a plain function rather than over a live HTTP round-trip, since closing an HTTP connection early on a sync generator running in FastAPI's threadpool hung teardown in this environment), `tests/integration/test_api_pipeline.py` (`process_frame` against a `StubPredictor` and a recorded/synthetic frame: full frame → event → snapshot file → SQLite row cycle, plus a duplicate-suppression check). `uv run pytest` 98/98 (was 86). Manually verified against a running `uvicorn` process: `/api/health`, `/api/status`, `/api/events` all correct over HTTP, `model_version` correctly reporting `"round1"` from the promoted metadata — not run against a live camera/mobile stream this session (needs the hardware, same caveat pattern as Phase 4). |
| 2026-07-24 | **Phase 6 Angular dashboard built and gate satisfied.** Slice spec in `.claude/feature-specs/phase6-angular-dashboard.md`. Scaffolded `ui-services/angular/` as Angular 20.3 (standalone components, routing, SCSS) via `npx @angular/cli@20`. Hit the same exFAT-mount limitation already documented for `.venv`: default npm installs symlink `node_modules/.bin/*`, which fails with `EPERM` on exFAT — fixed with a committed `ui-services/angular/.npmrc` (`bin-links=false`); `npm install`/`ng build`/`ng test` all work fine without those symlinks. Built `core/services/api.service.ts` (typed wrapper over all six Phase 5 endpoints), `core/models/` (status/event/health interfaces mirroring the pydantic schemas), `shared/nav/` (top nav, standalone routes for `/live` and `/events`), `features/live-monitoring/` (Page 1: `<img>` bound to `/api/stream`, stats panel + FPS + camera-connected dot + violation alert banner polling `/api/status` every second via `interval`+`switchMap`), `features/event-log/` (Page 2: table from `/api/events` polled every 5s, "View" opens the evidence image in an inline modal). Found and fixed a real gap while wiring this up: `configs/api.yaml` already declared `cors_allowed_origins: ["http://localhost:4200"]` but `api-services/main.py` never wired `CORSMiddleware` — the dashboard's dev server would have been silently blocked calling the API; added the middleware sourced from that same config key, plus `api-services/tests/test_cors.py`. 11 new Karma/Jasmine tests (`api.service.spec.ts`, `nav.spec.ts`, `live-monitoring.spec.ts`, `event-log.spec.ts`, `app.spec.ts`), all passing headless (`ChromeHeadless`); `ng build` production bundle succeeds. `uv run pytest` 99/99 (was 98). Manually verified end to end: started the real `uvicorn` API (no camera attached in this dev environment, so the background worker never starts, per `main.py`'s `if settings.camera_url and app.state.model_loaded` guard) alongside `ng serve`, loaded both pages in a Playwright-driven browser — Live Monitoring correctly showed "Camera disconnected"/"0 FPS"/all-zero stats (accurate given no camera), no console errors; since no live violation could be triggered without hardware, inserted one synthetic event directly into the running server's `EventStore` (same schema `add_event` used by the real pipeline) with a drawn evidence JPEG, reloaded `/events`, confirmed the row appeared and "View" opened the real snapshot image in the modal — then deleted the synthetic `outputs/events.db`/snapshot so no test data was left behind. `webcam`/mobile-stream live-camera trigger itself remains unverified against physical hardware, consistent with the same caveat carried since Phase 4/5. |
| 2026-07-24 | **Phase 6 dashboard restyled with Tailwind CSS** (user feedback: the plain custom-CSS look read as a toy project, not a professional monitoring tool). Installed `tailwindcss` + `@tailwindcss/postcss` + `postcss` as dev dependencies; added `ui-services/angular/.postcssrc.json` and a `src/tailwind.css` entry point (kept separate from `src/styles.scss` since Dart Sass tries to resolve a bare `@import "tailwindcss"` as a Sass partial and fails — `tailwind.css` is a plain-CSS file so it skips Sass and goes straight through PostCSS), registered in `angular.json`'s `build`/`test` `styles` arrays alongside the now-empty `styles.scss`. Defined a small `@theme` token set (Inter font, one restrained brand blue, semantic green/red reserved for compliance status only) rather than reaching for arbitrary colors per component. Rewrote every template to replace the hand-rolled BEM-style CSS with Tailwind utilities and deleted the now-unused component `.scss` files (`nav`, `app`, `live-monitoring`, `event-log`): nav is now a dark sticky header with a pill-style active-route indicator; Live Monitoring became a KPI-card row (persons/helmet/no-helmet/violations, each with an icon) above a dark video-card feed + system-status detail card, with the violation banner getting an animated (`animate-ping`) status dot; Event Log got a proper card-wrapped table with status-colored badges, an icon-empty-state, and a backdrop-blurred modal for the snapshot viewer. Updated the three specs that asserted on the old custom class names (`live-monitoring.spec.ts`, `event-log.spec.ts`) to query by role/alt-text instead, since those are stable across restyles and the point of the tests was behavior, not CSS class names. `ng test` 11/11 still passing headless; `ng build` production bundle succeeds (styles bundle grew from ~0.1 kB to ~17.8 kB, well inside the existing budget). Manually re-verified both pages end to end again with `uvicorn` + `ng serve` at a real desktop viewport (1440×900) via a Playwright-driven browser — screenshots confirmed the KPI grid, feed card, status panel, event table, and snapshot modal all render as designed; synthetic events were inserted and removed the same way as the prior verification pass, leaving no test data behind. |
| 2026-07-29 | **Phase 1 Round 2 (mobile-camera track) — automated data-prep run against 13 real clips.** User supplied `video_1.mp4`–`video_13.mp4` in `data/raw/videos/` (confirmed intentional after review found two distinct content types: `video_1`–`10`, 1080×1920 indoor/domestic footage, and `video_11`–`13`, 478×850, person walking in an unfinished room wearing a hardhat — both kept per explicit user confirmation, since the domestic clips also supply badly-needed background-negative and bare-head diversity). Spec: `.claude/feature-specs/phase1-round2-mobile-videos.md`. Built `scripts/preprocessing/extract_mobile_video_frames.py` (batch wrapper over the existing `extract_frames.py`), `scripts/preprocessing/thin_video_frames.py` (new — per-session sequential perceptual-hash thinning, motion-adaptive: a static clip collapses hard, a clip with real movement keeps proportionally more), and `scripts/annotation/auto_label_heads.py` (new — pre-annotates using the *deployed* v3 head detector, `ml/models/best.pt`, at conf 0.35 below the 0.5 operating threshold to favor recall for a reviewer starting point; previous rounds could only fall back to a generic COCO person detector since no head-level model existed yet). Ran the full automatable pipeline: 3,546 frames extracted (every 5th frame, 0 failures) → 508 kept after thinning → pre-annotated (121 `helmet` / 210 `no_helmet` boxes, 203/508 images with zero detections) → 508-task Label Studio review file (`data/interim/label_studio/round2_review_tasks.json`). 11 new tests (`tests/integration/test_thin_video_frames.py`, `test_extract_mobile_video_frames.py`, `test_auto_label_heads.py`), `uv run pytest` 138/138. `docs/workflow/dataset_plan.md` §Round 2 and `docs/workflow/label_studio_review.md` (new addendum) updated with the run's results and the round-2-specific Label Studio document-root setup. **Gate not satisfied — human review is the remaining step**, same pattern as every prior round: needs a person in Label Studio, out of this session's reach. |
| 2026-07-29 | **Phase 1 Round 2 human review complete; combined into `helmet-dataset-v4`.** All 508 Label Studio tasks reviewed (project `helmet-review-round2-mobile` id 6, 0 skipped), pulled via the API (`GET /api/projects/{id}/export`) rather than the UI export button since API access was already set up. Converted via `label_studio_to_yolo.py --require-all-reviewed` (508 written, 0 skipped) → `data/interim/round2_reviewed_labels/`. QC clean (0 issues, 508 files, 324 boxes); class balance within target (majority fraction 0.645). Split by session (`split_by_video.py`, seed 42): 10 sessions → train, 1 → val, 2 → test (395/36/77 frames), `data/metadata/splits/round2_splits.csv`. Built new `scripts/dataset_split/combine_datasets.py` (3 new tests) to merge an already-assembled dataset with a freshly-split flat source without re-stratifying or disturbing either source's existing split — copies `helmet-dataset-v3` wholesale, assembles Round 2 into the same output, checks for filename collisions. Ran it: **`helmet-dataset-v4`** built at `data/processed_v4/` — 1,154 images (911/101/142 train/val/test), 1,499 `helmet` / 1,172 `no_helmet` boxes, 217 background images (18.8%, now *over* the 5-10% target rather than under it). `validate_dataset.py` clean on val/test; train has 3 harmless near-duplicate groups (6 files, no cross-split leakage — the sequential thinning only compares each frame to its immediately-preceding kept frame, so two non-adjacent visually-identical empty-room moments in `video_8`/`video_9` both got kept). Full record: `data/metadata/dataset_info_v4.json`. `uv run pytest` 141/141 (was 138). This is the first dataset version with real mobile-domain data — the Phase-2 domain-share target (30-40%) is now met. **Not done:** re-training — `data/processed_v4/` still needs to go through `notebooks/02_training.ipynb` (img_size 960) and `scripts/evaluation/head_reliance_test.py` before it's a deployable model. |
| 2026-07-29 | **`helmet-dataset-v4` rebuilt after a composition review found two defects.** The user questioned the number of empty-room images; investigating it surfaced a second, more serious problem alongside it. (1) **Split defect:** the random session split had sent all three hardhat clips (`video_11/12/13`) to train, so val and test contained **zero** mobile-domain `helmet` boxes — the model could be trained on domain-matched helmets but not measured on them, defeating the purpose of collecting Round 2. Fixed by adding `--pin-session NAME=SPLIT` to `scripts/dataset_split/split_by_video.py` (refactored the session assignment out into a testable `assign_sessions()`; 9 new tests) and pinning `video_1=val`, `video_12=val`, `video_7=test`, `video_13=test` — every split now holds both a hardhat and a domestic clip (mobile `helmet`/`no_helmet` boxes: train 46/106, val 41/27, test 28/76). (2) **Background over-representation:** train was 22.3% background, ~2x the conventional ~10%, pressing on recall — the metric the project is closest to failing (v3 `no_helmet` recall 0.7909 vs 0.80 target). Analysis first established the frames were *not* redundant filler (127 distinct scenes among 204 at phash≤10), so the fix is a cap, not a purge. New `scripts/preprocessing/balance_background_frames.py` (12 new tests) caps the share and chooses which frames survive by farthest-point sampling on perceptual hash — distinct scenes kept, redundant views of the same empty room dropped. Train 189 → 89 background (22.3% → 11.9%), drops landing where intended: `video_8` (55), `video_9` (23), `video_10` (5). val/test background deliberately untouched — there it measures the false-alarm rate, which matters because a spurious `no_helmet` box raises a violation event and writes a snapshot. A real off-by-one surfaced during testing (`0.12*88/0.88` floors to 11 in binary floating point where 12 is exactly valid) and was fixed in the implementation, not the test. **Final v4:** 1,054 images (747/144/163), 1,499 `helmet` / 1,172 `no_helmet`, 117 background (11.1%), mobile-domain share 39.0%; `validate_dataset.py` now clean on **all three** splits (balancing also removed the 3 near-duplicate groups the first build had in train). `uv run pytest` 162/162 (was 141). Also corrected a **misleading claim** in the first build's metadata: `phase2_domain_share_30_40_pct: true` is technically met at 39%, but all 115 mobile `helmet` boxes come from three clips in one room with ~2-3 people and a single white hardhat — domain-matched for camera/scene/lighting, **not** for helmet variety or location. That limitation is now recorded prominently in `data/metadata/dataset_info_v4.json` → `known_issues` and flagged in `docs/workflow/dataset_plan.md`; collecting more varied hardhat footage is the highest-value next data task. |
| 2026-07-30 | **`helmet-dataset-v4` trained on Colab, gate passed, promoted as `final`.** Ran `notebooks/02_training.ipynb` (100 epochs, `img_size 960`) twice against the corrected `helmet-dataset-v4`: once from fresh COCO (`yolo11n.pt`), once warm-started from `artifacts/checkpoints/v3/best.pt` (v4 = v3 + Round 2 mobile frames, so v3's head-level weights are a closer starting point than Round 1's person-level ones) — added a `WARM_START` toggle + step 6 comparison cell to the notebook so both attempts save to separate Drive folders and get compared side by side rather than one silently overwriting the other. Results: COCO mAP50 0.9241/mAP50-95 0.6367/`no_helmet` recall 0.8495; warmstart_v3 mAP50 0.9247/mAP50-95 0.6305/`no_helmet` recall 0.8353 — mAP50 gap is noise-level (0.0006) and COCO actually had higher recall on both classes, but the user picked warmstart_v3 to promote. Ran `head_reliance_test.py --version v4`: **0% class-unchanged** (292/292 boxes disappeared when blanked) — gate passed, same clean result as v3. `evaluate_model.py` doesn't support `--version` (hardcoded to `--round N`/`artifacts/checkpoints/round<N>/`), so — mirroring the precedent already set for v3 — went straight to `promote_model.py --version v4 --status final`: `ml/models/best.pt` now serves v4, `artifacts/experiment_results/v4/metadata.json` written. **First version to clear all three PRD §2 targets**: mAP50 0.9247 ✅, `no_helmet` precision 0.9510 ✅, `no_helmet` recall 0.8353 ✅ (v3 had missed recall at 0.7909). Re-ran `validate_deployed_accuracy.py --version v4` at the existing `configs/inference.yaml` settings (img_size 640, conf_threshold 0.5 — tuned for v3's mobile-domain gap, which v4 was built to close): `no_helmet` precision 0.9222 ✅, recall 0.8280 ✅, both clear target at the current config, so no re-tuning needed; report at `docs/reports/accuracy_validation_v4.md`. Phase 2 and Phase 3 gates now satisfied for the first time (previously waived/partial on Round 1). **Not done:** Phases 4-7 (inference/API/dashboard/tests) still reference the provisional Round 1/v3 model in their own text and haven't been re-run against v4 specifically, even though `ml/models/best.pt` now points at it — re-verification recommended before Phase 8. |
| 2026-07-30 | **Phases 4, 5, and 7 re-verified live against `v4`; Phase 6 deliberately skipped.** Closes the gap flagged in the previous entry. **Phase 4:** `test_inference_pipeline.py` already exercised the real `v4` weights as part of the full suite; additionally ran the CLI by hand — image mode against a real `v4` test image (1 detection, annotated frame written), video mode against a real hardhat clip (`video_12.mp4`, 30 frames, 0 violation events) — then double-checked the 0-events result wasn't a silent failure by calling `Predictor.predict` directly per-frame: `helmet` detected at 0.79-0.86 confidence on all 30 frames, i.e. correctly read as compliant, not "no output." Webcam/stream not re-verified live, same no-hardware caveat as every prior round. **Phase 5:** `test_functional.py` passed against `v4` via `TestClient`; additionally started the real service standalone (`uvicorn main:app --app-dir api-services`) and hit it live — `GET /api/health` returned `{"model_loaded":true,"model_version":"v4",...}`, `GET /api/status` returned the expected no-camera-attached state, both confirming the live (non-test-double) service boots correctly against `v4`. **Phase 6:** explicitly **not** re-verified — reasoned as unnecessary rather than skipped by oversight: the dashboard only consumes the API's JSON contract, which is unchanged between `v3`/`v4` (no dashboard code reads model version or detection internals), and the prior Phase 6 verification already exercised every UI code path with synthetic events independent of which model backs the API; a model swap with no schema change gives no reason to expect a different result. **Phase 7:** `validate_deployed_accuracy.py --version v4` (`docs/reports/accuracy_validation_v4.md`) and `test_latency.py`'s auto-written `docs/reports/performance_v4.md` (mean latency 257.1 ms, vs `v3`'s 586.0 ms) both already existed from the previous entry's session; re-confirmed here as still current. Stress suite (model-version-agnostic) unaffected. Consolidated all of the above into a new `docs/reports/testing_v4.md`, mirroring `testing_round1.md`'s structure. Project Status table's Phases 4/5/7 rows updated to "re-verified against `v4`"; Phase 6 row records the deliberate-skip reasoning inline. `ng test` not re-run (no reason to expect a change, per the Phase 6 reasoning above). **Gate → Phase 8: satisfied.** |
| 2026-07-24 | **Phase 7 testing run and gate satisfied.** Slice spec in `.claude/feature-specs/phase7-testing.md`. Added `configs/testing.yaml` (round-independent latency/stress budgets from spec §14). **Functional:** `tests/end_to_end/test_functional.py` (6 new tests) exercises every FR-1–FR-10 behavior through the real running FastAPI app — health, status, a full violation cycle end to end through `/api/events`/detail/snapshot, FR-5 duplicate suppression, FR-6 grace-period reset (two distinct events), CORS — reusing the `process_frame`-in-place-of-a-camera substitution from Phase 5's own gate check. **Accuracy validation:** built `ml/evaluation/deployed_accuracy.py` (reuses `ml.evaluation.error_analysis`'s IoU-matching machinery) + `scripts/evaluation/validate_deployed_accuracy.py --round N`, which re-runs Phase 3's test-split evaluation through `ml.inference.predictor.Predictor` — the object the deployed service actually loads — instead of Phase 3's bare `ultralytics.YOLO.val()`, to catch notebook-vs-service preprocessing drift; computes precision/recall at the deployed operating threshold only (mAP50 is a ranking metric unaffected by which code calls the model, already covered by Phase 3). Ran against Round 1: `no_helmet` precision 0.8559 ✅, recall **0.8120 ✅** — notably clearing the target Phase 3's bare-model measurement narrowly missed (0.7905), attributed to differing single-image vs batched/letterboxed preprocessing, not a model change; report at `docs/reports/accuracy_validation_round1.md`. 4 new unit tests (`ml/tests/test_deployed_accuracy.py`) plus one real-model integration test (`tests/end_to_end/test_accuracy_validation.py`). **Performance:** `tests/performance/test_latency.py` measures `Predictor.predict` latency over 30 real test-split images — mean 665.0 ms, under the hardware-agnostic <1000 ms spec §14 budget ✅; derived FPS (~1.5) is far under the PRD's GPU/CPU targets but reported, not gated, since this dev machine has no dedicated GPU and isn't the Phase 8 target hardware (same caveat pattern as `webcam`/`stream` since Phase 4); report at `docs/reports/performance_round1.md`. **Stress:** `tests/performance/test_stress.py` (3 new tests) — 300-frame long-running-stream stability (no crash/state drift on an all-clear stream), camera-disconnect/reconnect recovery (`InferenceWorker` against a fake flaky `cv2.VideoCapture`, monkeypatched `time.sleep`), and 20 concurrent `LiveState`-reader threads racing a `process_frame` writer thread (no torn reads/exceptions) — all passing. Consolidated findings in `docs/reports/testing_round1.md`. `uv run pytest` 114/114 (was 99, +15); `ng test` (Karma/Jasmine, `ChromeHeadless`) 11/11 unchanged from Phase 6 — run via `node node_modules/@angular/cli/bin/ng.js test` since `bin-links=false` (the repo's exFAT `.npmrc` workaround) means `npx ng` can't resolve the binary directly, only `npm run`/direct `node` invocation can. Phase 7 gate satisfied; only carried-forward gaps (no physical camera, no dedicated GPU, Round 2 mobile data pending) remain, same as documented in Phases 1/2/4/5/6. |
| 2026-07-31 | **Phase 8 deployment gate satisfied — POC done.** Prior sessions (2026-07-24/25, not previously reflected in this table) had already built `deployment/local/{start,stop}.sh` and iterated their timing/port-check logic against a real mobile IP-Webcam stream; a live-camera-source-control slice (`.claude/feature-specs/live-camera-source-control.md`) then let an operator connect/disconnect that camera live from the dashboard's gear-icon popover instead of only via a static `.env` `CAMERA_URL`, and a CPU-only OpenVINO export (`ml/models/best_openvino_model/`, regenerated automatically by `promote_model.py`) cut per-frame latency ~3x to make a usable live FPS possible on this dev machine without a GPU. This session: found that work sitting uncommitted with one real test regression (`tests/performance/test_stress.py`'s hardcoded `LiveState.snapshot()` field set was never updated for the new `camera_url` field) — fixed it, re-ran the full suite (`uv run pytest` 170/170, `ng test` 67/67) and confirmed clean. Wrote `docs/deployment/local.md` (fresh-clone setup, one-command and manual run paths, three ways to connect a camera, a live demo checklist). Verified the checklist against the **actual already-running deployment** rather than a fresh simulation: `GET /api/health` → `model_loaded: true, model_version: "v4"`; `GET /api/status` → `camera_connected: true, camera_url: "http://172.20.10.2:8080/video"`; `ng serve` on port 4200 reachable; `GET /api/events` returned 40 real `helmet_violation` events spanning 2026-07-24 to 2026-07-31; fetched `EVT0040`'s snapshot directly (`GET /api/events/EVT0040/snapshot` → HTTP 200, `image/jpeg`, 374,845 bytes) — a real annotated frame, not a stub. Updated the Deliverables Checklist (all six now met) and the Project Status table's Phase 8 row. **Gate → POC done: satisfied.** Remaining known gaps, all pre-existing and documented, not new: `docker/` untouched (stretch goal, `Dockerfile.ui` still targets the scaffold's Streamlit default, not Angular); performance tuning is specific to this CPU-only dev machine, not a dedicated GPU target. |
| 2026-07-31 | **Docker stretch goal made to actually work, with a user guide (`docs/deployment/docker.md`).** Follow-up to the entry above, which had left `docker/` untouched. Found it was more broken than "not adapted for Angular": `docker/Dockerfile.api` didn't copy `scripts/` or `artifacts/experiment_results/`, both of which `api-services/main.py` needs at import/startup time (`scripts.utilities.config`/`logging_setup`, and the promoted model's metadata for `/api/health`) — it would have crashed on boot even for the Python side alone. Its `pip install -r requirements.txt` also failed outright on the exported file's leading `-e .` line (`ERROR: ... cannot be installed when requiring hashes` — that line had apparently never been exercised through plain `pip`, only `uv sync`). Rewrote `Dockerfile.api` (correct file layout so `main.py`'s `REPO_ROOT`-relative sys.path logic resolves the same way it does outside Docker; filters the `-e .` line at install time rather than hand-editing the auto-generated requirements.txt) and `Dockerfile.ui` (multi-stage `node:20-alpine` build → `nginx:alpine`, new `docker/nginx.conf` for Angular's client-side-routing SPA fallback — the original targeted the scaffold's default Streamlit UI and could never have built). Updated `docker-compose.yml`: bind-mounts `ml/models/`, `artifacts/experiment_results/`, `outputs/` from the host (model re-promotion without a rebuild, event/snapshot data survives `docker compose down`); UI published on 4200, not the stale Streamlit-era 8501. Added a root `.dockerignore`. **Actually built and ran both containers** (one retry needed for a transient `pip install` network timeout on a large wheel, unrelated to the Dockerfile) on non-conflicting test ports, since the real deployment was live on 8000/4200 throughout — confirmed `/api/health` (`model_loaded: true, model_version: "v4"`), `/api/status`, the dashboard root and a client-side route (`/events`, HTTP 200 via the nginx fallback), and a CORS header check, all correct; cleaned up test containers/images afterward and confirmed the live host demo was undisturbed. Found one genuine limitation while testing, not a bug: connecting to a real LAN camera that works fine when `api-services` runs on the host **timed out** from inside the container on Docker's default bridge network — documented with the standard fix (`network_mode: host`, Linux-only) in `docs/deployment/docker.md`, explicitly flagged there as reasoned-not-live-verified (would have required rebinding the live demo's port). Cross-linked the new guide from `README.md`, `docs/deployment/local.md`, and this file. Docker remains a stretch goal, not the required deployment path — `docs/deployment/local.md` still is — this only makes the optional path usable for anyone who wants it. |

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
**Status:** 🟢 Complete · *updated 2026-07-23* — restarted 2026-07-22 on a new source
dataset; all steps 1.1–1.8 done, gate satisfied for `helmet-dataset-v2`.

> **Source change, 2026-07-22 (user decision).** The Kaggle "Safety Helmet and Reflective
> Jacket" bootstrap was **abandoned after reviewing its auto-generated labels** and has been
> deleted from the repo. Phase 1 now builds on a **hand-picked subset of a public GitHub
> helmet dataset** — 654 images stored in `data/raw/images/`, whose filename families
> (`000000.jpg`, `part2_*.jpg`, `PartA_*.jpg`, `PartB_*.jpg`) identify it as SHWD
> ("Safety Helmet Wearing Dataset") or a derivative. The pipeline shape is unchanged
> (validate → pre-annotate → human review → QC → split); the two things that change are the
> **input** and the fact that the source ships **no annotations alongside the images**, so
> classes are set by the reviewer rather than derived from source equipment boxes.

### 1.1 Dataset Planning
Keep `docs/workflow/dataset_plan.md` + `data/metadata/dataset_info.json` current:
- Classes: `helmet` (0), `no_helmet` (1) — full-person boxes only, per §6.4/§6.8.
- Sources: GitHub helmet subset (this phase) + mobile recordings (§6.3, later round).
- Targets from §6.7: 1,500–3,000 total images; ≥65/35 class balance; 5–10% background
  negatives; Phase 2 domain share 30–40%. The 646-image curated set is deliberately below
  the image-count target — see the gate below for how that shortfall is carried.
- Edge cases to cover (§6.3, §6.4): helmet carried in hand, person facing away, partial
  occlusion, multi-person scenes, truncated persons at frame edge.

### 1.2 Remove the Old Public Dataset ✅ *done 2026-07-22*
Everything Kaggle-derived is gone, so nothing downstream can silently train on it:
- Deleted `data/raw/kaggle_helmet/` (303 MB), `data/processed/{images,labels}/`,
  `data/processed/dataset.yaml`, the Kaggle Label Studio task files, and
  `data/metadata/splits/kaggle_splits.csv`.
- Deleted the two Kaggle-only entry points, `scripts/data_collection/select_kaggle_subset.py`
  and `scripts/dataset_split/assemble_kaggle_dataset.py`, plus
  `scripts/annotation/relabel_cli.py` (superseded by `auto_label_persons.py`, 1.4).
- **Kept and reused:** `ml/preprocessing/relabel_person_boxes.py` (person-box/helmet-zone
  geometry + its 24 unit tests), the Label Studio bridge
  (`yolo_to_label_studio.py` / `label_studio_to_yolo.py`), `qc_annotations.py`,
  `class_balance_audit.py`, `check_dataset_scan.py`, `extract_frames.py`,
  `split_by_video.py`. The source is re-downloadable from the Kaggle URL recorded in
  `data/README.md` if it is ever wanted back.

### 1.3 Raw Image Validation & Deduplication ✅ *done 2026-07-22*
`scripts/validation/validate_raw_images.py` — the intake gate for a freshly collected
directory, run **before** any labelling effort is spent on it:
- **Corrupt / unreadable files:** `Image.verify()` *and* a full `Image.load()` decode (verify
  alone only reads the header, so truncated JPEGs pass it and then fail mid-training), plus a
  zero-dimension check.
- **Exact duplicates:** SHA-256 over file bytes.
- **Near duplicates:** perceptual hash (pHash) within `--phash-threshold` Hamming distance —
  catches the rescaled/re-encoded copies of the same photo that a hand-picked subset of a
  public dataset routinely contains. Duplicates matter beyond wasted review time: one copy in
  train and another in test leaks the test set and inflates the reported metrics.
- Within each duplicate group the first filename in sorted order is kept, the rest removed.
  Removal is opt-in (`--apply`); rejects are **quarantined** to `data/interim/rejected/`
  by default (`--on-reject delete` to unlink), so a wrong call is recoverable. Without
  `--apply` the script reports and exits 1, so it can gate a pipeline.
- Report → `data/metadata/raw_image_validation.json` (committed: it is the record of what was
  dropped and why). Tests: `tests/integration/test_validate_raw_images.py`.

**Result on the new set:** 654 images scanned → **0 corrupt**, 7 duplicate groups
(2 exact, 5 near) → **8 files quarantined**, **646 usable images**. Each near-duplicate pair
was eyeballed before removal — all were the same photograph at a different resolution/crop.

### 1.4 Pre-Annotation — YOLO Labels for Review ✅ *done 2026-07-22*
`scripts/annotation/auto_label_persons.py` produces the YOLO-format labels the reviewer
starts from, written to `data/interim/auto_labels/`:
1. Run pretrained `yolo11n.pt` (COCO, `artifacts/pretrained/`) on each image, keep class-0
   (`person`) detections at confidence ≥ 0.4, clipped to image bounds. Person boxes are the
   expensive part to draw by hand and the cheap part to verify — the opposite of the class.
2. Assign each person box a class:
   - **If a source annotation exists** for the image (`--source-annotations DIR`, Pascal-VOC
     `.xml` as SHWD ships it, or YOLO `.txt`): boxes named by `--helmet-class-names`
     (default `hat,helmet`) are the head-level helmet signal, and a person box whose upper
     `--helmet-zone-fraction` (default 0.3) contains one becomes `helmet`, all others
     `no_helmet`. This is the **same geometry as the Kaggle bootstrap**, reusing the
     already-unit-tested `ml/preprocessing/relabel_person_boxes.py` — extended with a VOC
     parser (`parse_voc_annotation_file`) for this source's format.
   - **Otherwise** (the current situation — `data/raw/annotations/` is empty, the user stored
     images only): every person box gets `--default-class`, which defaults to `no_helmet`.
     Deliberate choice: a box that slips through review unfixed then produces a *visible*
     false alarm in the demo rather than a silently missed violation.
3. `--report data/metadata/auto_label_report.json` records the settings, the box/image counts,
   and the list of images that had **no helmet signal** — i.e. every image whose classes are
   guesses, so the review pass knows exactly what it must look at (currently: all of them).

**Optional accelerator, not required:** dropping SHWD's `Annotations/*.xml` into
`data/raw/annotations/` and re-running with `--source-annotations data/raw/annotations`
turns step 2 into the geometric path, so the reviewer confirms classes instead of setting
them. The code path exists and is tested either way.

### 1.5 Human Review Pass — Label Studio ✅ *done 2026-07-23*
Replaces CVAT (spec/TDD name it; Label Studio is functionally equivalent here and is what is
installed). Full click-path in `docs/workflow/label_studio_review.md`:
- `scripts/annotation/yolo_to_label_studio.py` → `data/interim/label_studio/review_tasks.json`
  with the auto-labels attached as **predictions**, images served in place from
  `data/raw/` via local-file serving. One project (`helmet-review-v2`, id 4) over the whole
  646-image set — the split happens *after* review (1.7), so there was nothing per-split to
  keep aligned.
- Reviewer fixed boxes and set classes per the §6.4 annotation policy: helmet-in-hand →
  `no_helmet`; facing away with helmet visible → `helmet`; truncated person annotated only if
  head + torso visible. Missed person boxes added; spurious ones deleted; images with
  genuinely no people submitted as empty (background) annotations.
- Exported JSON → `scripts/annotation/label_studio_to_yolo.py --require-all-reviewed` →
  `data/interim/reviewed_labels/`. **646/646 tasks reviewed, 0 skipped** — the flag's
  fail-loud check passed clean, so nothing stale reached the training set.

### 1.6 Post-Review QC ✅ *done 2026-07-23*
- `scripts/validation/qc_annotations.py --labels data/interim/reviewed_labels --num-classes 2`
  — **clean**: 0 invalid boxes, 0 degenerate boxes, 0 out-of-range classes, 0 duplicate
  annotations, 0 malformed lines (646 files, 2,451 boxes).
- `scripts/validation/class_balance_audit.py --labels data/interim/reviewed_labels` — **helmet
  1,415 / no_helmet 1,036 → 57.7%/42.3%, within the ≥65/35 target** (comfortably better than
  the rejected v1 Kaggle build's 67.1/32.9). No SHWD supplementing needed.
- `scripts/validation/validate_dataset.py --images … --labels …`, run per split after 1.7 —
  clean on train/val/test: 0 corrupted, 0 zero-dimension, 0 missing/orphan labels, 0 duplicate
  groups.

### 1.7 Dataset Split ✅ *done 2026-07-23*
`scripts/dataset_split/split_dataset.py` — for still images, where each image is an
independent scene:
```bash
uv run python -m scripts.dataset_split.split_dataset \
    --images data/raw/images --labels data/interim/reviewed_labels \
    --output data/processed --train 0.8 --val 0.1 --test 0.1 --seed 42
```
- **Stratified by each image's class composition** (`helmet_only`, `no_helmet_only`, `mixed`,
  `background`) rather than uniformly random: with ~65 val images, a plain random split can
  leave val/test with almost no `no_helmet` examples — the class every alert depends on.
  Small strata are forced to reach val and test rather than rounding entirely into train.
- Seeded shuffle → the same inputs always produce the same split.
- Refuses to run if any image lacks a label file (`--allow-missing-labels` to override) — an
  unlabeled image is an unfinished review, not a background negative.
- Writes `data/processed/{images,labels}/{train,val,test}/` + `dataset.yaml` (`nc: 2`,
  `names: {0: helmet, 1: no_helmet}`), the split assignment list to
  `data/metadata/splits/image_splits.csv`, and per-split counts to
  `data/metadata/statistics.csv`. Tests: `tests/integration/test_split_dataset.py`.
- **Video frames must not go through this script** — adjacent frames of one clip are
  near-duplicates and would leak across splits. `scripts/dataset_split/split_by_video.py`
  stays for the mobile recordings (§6.6), splitting by source clip.
- `scripts/validation/check_dataset_scan.py` applies at Phase 2 training time (it parses
  Ultralytics' own scan log), not here — nothing to run yet.

**Result:**

| split | images | helmet | no_helmet | background |
|---|---|---|---|---|
| train | 516 | 1,130 | 839 | 4 |
| val | 65 | 158 | 80 | 1 |
| test | 65 | 127 | 117 | 1 |
| **total** | **646** | **1,415** | **1,036** | **6** |

All four strata (`helmet_only`, `no_helmet_only`, `mixed`, `background`) are represented in
every split.

### 1.8 Provenance & Versioning (§6.9) ✅ *done 2026-07-23*
- `data/README.md` records: source dataset + URL, how the 654-image subset was selected, what
  1.3 removed, the pre-annotation settings and git commit, the annotation policy version, the
  review tool/version, and the finished review + QC + split results.
- The assembled set is tagged **`helmet-dataset-v2`** in `data/metadata/dataset_info.json`
  (`status: "built"`) (v1 was the deleted Kaggle build — reusing the string would make two
  different datasets indistinguishable in a model's `metadata.json`). Datasets are gitignored,
  so archive the zipped `data/processed/` alongside its Drive upload; `data/metadata/` is
  committed and is the in-repo record.

### Later round — Mobile Camera Recordings (§6.3) — 🟢 complete, updated 2026-07-29
The path to domain-matched data for the final demo model. 13 real clips landed in
`data/raw/videos/` (not the originally-sketched `data/raw/mobile_recordings/` path —
`data/raw/` is immutable, so left as placed). Full plan in
`.claude/feature-specs/phase1-round2-mobile-videos.md`; detailed results in
`docs/workflow/dataset_plan.md` §Round 2. Pipeline run end to end: extraction (3,546
frames) → per-session near-duplicate thinning (→ 508 kept) → head-level pre-annotation
via the deployed `ml/models/best.pt` (v3) → human review in Label Studio (project
`helmet-review-round2-mobile`, 508/508 reviewed) → QC/split by session →
**`scripts/dataset_split/combine_datasets.py` merged the reviewed frames with
`helmet-dataset-v3` into **`helmet-dataset-v4`** (1,054 images, `data/processed_v4/`).
Annotation scheme is head-level (`docs/workflow/head_annotation_guide.md`), not the
full-person definition this subsection originally pointed at — `helmet-dataset-v3`
superseded that project-wide on 2026-07-28. Re-training on `v4` is the next step, not yet
run.

### Gate → Phase 2
- [x] Old public dataset fully removed from `data/` and `scripts/` (1.2).
- [x] Raw set validated and deduplicated: 0 corrupt, 8 duplicates quarantined, 646 usable
      images; report committed at `data/metadata/raw_image_validation.json`.
- [x] YOLO-format pre-annotations generated for every usable image
      (`data/interim/auto_labels/`), with the no-helmet-signal list recorded for the reviewer.
- [x] Split and validation tooling has tests passing (`uv run pytest`).
- [x] **Human review complete in Label Studio** and exported to
      `data/interim/reviewed_labels/` (1.5) — 646/646 tasks reviewed, 0 skipped.
- [x] `qc_annotations.py` clean and `class_balance_audit.py` within ≥65/35 on the reviewed
      labels (1.6) — 57.7/42.3.
- [x] `data/processed/{images,labels}/{train,val,test}/` + `dataset.yaml` assembled by
      `split_dataset.py`, with `statistics.csv` and `splits/image_splits.csv` regenerated (1.7)
      — 516/65/65, `validate_dataset.py` clean on all three.
- [x] `data/metadata/dataset_info.json` + `data/README.md` updated to describe
      `helmet-dataset-v2` as built, not as planned (1.8).

**Phase 1 gate: 🟢 satisfied** for `helmet-dataset-v2` against the targets it set out to
meet. Two spec §6.7 targets remain knowingly unmet — recorded, not quietly dropped:

| §6.7 target | Status with the 646-image set |
|---|---|
| 1,500–3,000 images | **646** — under target by more than half. Accepted as a deliberately small, hand-curated, human-reviewed set; the alternative (a larger auto-labeled set) is what was just abandoned. |
| Class balance ≥65/35 | ✅ **57.7% / 42.3%** — met, and better balanced than the rejected v1 build. |
| Background negatives 5–10% | ✅ measured, but **0.9% (6/646)** — far under target. The source is almost entirely people-present images; no curated hard negatives were available to add. |
| Phase-2 domain share 30–40% | **0%** — mobile recordings not started. |

Phase 2 training on this set is therefore expected to behave like a spec §6.2 Round-1 run
(pipeline validation + a usable first model), with the mobile-recording round still the route
to the final demo model and to the two unmet targets above.

---

## Phase 2 — Model Training (Colab, T4 GPU)

**Spec sections used:** §7 Model Training, §16 stack.
**Status:** 🟡 In Progress · *updated 2026-07-24* · Round 1: 🟢 trained · Round 2: 🔴 blocked on mobile-recording data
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

### 2.2 Round 1 — Phase 1 dataset only — ✅ done 2026-07-24
- Fine-tuned `yolo11n.pt` on `helmet-dataset-v2` (516/65/65 split) via `notebooks/02_training.ipynb` on a Colab T4: 100 epochs, imgsz 640, batch 16, patience 20, seed 42, `lr0=0.001`, mosaic/HSV/hflip augmentation on (see `artifacts/checkpoints/round1/args.yaml` for the full hyperparameter record).
- Purpose: validate the full pipeline (conversion → training → evaluation → export → inference) end to end. Expect mediocre live-camera accuracy — acceptable per §6.2's expectation note.
- Loss curves (`results.csv`, 100 rows): `train/box_loss` 1.043→0.532, `train/cls_loss` 2.399→0.387, `train/dfl_loss` 1.213→0.918, `val/box_loss` 1.069→0.657 — smooth, no divergence or NaNs; val loss tracks train loss down without a widening gap, so no obvious overfitting despite the 646-image set.
- **Test-split metrics** (`model.val(split="test")`, `artifacts/checkpoints/round1/test_metrics.json`): mAP50 **0.893**, mAP50-95 **0.692**. Per-class: `helmet` precision 0.869 / recall 0.827 / AP50 0.895; `no_helmet` precision 0.911 / recall **0.7905** / AP50 0.890.
  - Against the PRD §2 targets (mAP50 ≥0.75, `no_helmet` precision ≥0.80, `no_helmet` recall ≥0.80): mAP50 and `no_helmet` precision already clear the bar on Round 1 alone; `no_helmet` recall (0.7905) is fractionally under 0.80. Expected and not a blocker here — Round 1 is the pipeline-validation round per §6.2, trained on a dataset with 0% mobile-domain share; final acceptance against these targets is a Phase 3 job, done on Round 2.
- Saved from Drive to `artifacts/checkpoints/round1/`: `best.pt`, `last.pt`, `best.onnx`, `results.csv`, `args.yaml`, `test_metrics.json`. (Weights and run outputs are gitignored per repo convention — this directory is the local record, not a committed artifact.)

### 2.3 Round 2 — Combined Phase 1 + Phase 2 dataset — 🔴 not started
- Blocked on the Phase 1 "Round 2" mobile-camera recording session (`docs/workflow/dataset_plan.md`) — no mobile frames exist yet to combine with `helmet-dataset-v2`.
- Re-upload the combined dataset to Drive (or add the Phase-2 frames into the same folders and re-run), then re-run the same notebook end to end.
- Start from `yolo11n.pt` again, or continue from Round 1 weights — try both, keep whichever scores better on the test split.
- This produces the final demo model. Save to `artifacts/checkpoints/round2/`.

**Gate → Phase 3:** both rounds complete without loss anomalies (sane, decreasing loss curves); Round-2 `best.pt` + `last.pt` + `results.csv` + `args.yaml` + test-split metrics saved off the ephemeral Colab VM into Drive and `artifacts/`.

**Phase 2 gate status: 🟡 partially satisfied.** Round 1 is done and clean (loss curves sane, checkpoints + test metrics saved to `artifacts/checkpoints/round1/`), so the training pipeline itself is validated end to end. The gate as written requires *both* rounds, and Round 2 needs data that doesn't exist yet (mobile recordings) — this is a known, already-documented gap carried from the Phase 1 gate, not a new blocker discovered here. Phase 3 (evaluation) can reasonably start against the Round 1 model to exercise the evaluation pipeline, but promoting a model to `ml/models/` as the demo model should wait for Round 2.

*(See [Colab Training Notebook Plan](#colab-training-notebook-plan) below for the notebook's exact cell structure — it covers both rounds by re-running with the updated dataset.)*

---

## Phase 3 — Model Evaluation

**Spec sections used:** §7 output classes, §14 accuracy NFR, §19 success criteria.
**Status:** ⚪ Waived / Partial for Round 1 · *updated 2026-07-24* — pipeline built round-independent; re-run unchanged for Round 2.

**Deviation from the original plan, recorded here (not just in code comments):** the plan
called for `notebooks/04_error_analysis.ipynb`. Built as `ml/evaluation/error_analysis.py`
+ `scripts/evaluation/evaluate_model.py` instead — a script/module pair, not a notebook.
Reasoning: this logic (IoU matching, failure categorization) is exactly the kind of reusable
pipeline logic the skill's own conventions say belongs in `ml/` with `ml/tests/` coverage,
not in a notebook (which is exploration-only and untested by convention); a script is also
what makes `--round 2` a one-flag rerun instead of a notebook re-execution. No functionality
lost — the report and plots it produces are the same artifacts the plan asked for.

**Built, all four pieces round-independent (driven by `--round N`, `configs/evaluation.yaml`
holds the round-independent PRD §2 targets):**
- `ml/evaluation/targets.py` — `check_targets()` compares a round's `test_metrics.json`
  against `configs/evaluation.yaml`'s targets, returns a `TargetsReport`.
- `ml/evaluation/error_analysis.py` — `run_error_analysis()`: greedy IoU matching between
  predictions and ground truth on the test split, classifies true positive / misclassification
  (right box, wrong class) / false positive / false negative, saves annotated failure crops
  (red=FP, orange=FN, yellow=wrong-class) and a JSON report with worst offenders.
- `ml/evaluation/metadata.py` — `build_metadata()` / `write_metadata()`: assembles
  `artifacts/experiment_results/<round>/metadata.json` from the checkpoint's
  `test_metrics.json` + `args.yaml` + `data/metadata/dataset_info.json`, per
  `assets/templates/model_metadata.example.json`.
- `scripts/evaluation/evaluate_model.py --round N`: checks targets, reproduces the
  confusion matrix / PR curve locally against the promoted weights (Colab's own plots
  aren't part of the checkpoint download), runs error analysis, writes
  `docs/reports/evaluation_round<N>.md`.
- `scripts/evaluation/promote_model.py --round N --status {provisional,final} --notes "..."`:
  copies `best.pt`/`last.pt`/`best.onnx` to `ml/models/`, writes the metadata JSON.
  `--status provisional` for a round that doesn't yet clear every PRD §2 target (the honest
  case — nothing is hidden, `targets_met`/`targets_all_met` are recorded in the JSON either
  way); `--status final` once a round clears them all.
- 19 unit tests across `ml/tests/test_targets.py`, `test_error_analysis.py` (IoU math, greedy
  matching, YOLO-label loading), `test_metadata.py`.

**Round 1 results** (`docs/reports/evaluation_round1.md`, full detail):

| Metric | Target | Actual | Met |
|---|---|---|---|
| mAP50 (overall) | ≥0.75 | 0.8929 | ✅ |
| no_helmet precision | ≥0.80 | 0.9113 | ✅ |
| no_helmet recall | ≥0.80 | 0.7905 | ❌ (0.0095 under) |

Error analysis over the 65-image test split: 34/65 images had ≥1 failure; 200 true positives,
10 misclassifications, 33 false positives, 34 false negatives. Failure crops in
`outputs/training/metrics/round1/failures/`, full list in
`outputs/training/metrics/round1/error_analysis_report.json`. Confusion matrix / PR curves
in `outputs/training/{confusion_matrix,PR_curve}/round1/`.

**Promoted `round1` as `status: "provisional"`** (`artifacts/experiment_results/round1/metadata.json`,
`ml/models/{best.pt,last.pt,best.onnx}`) — not `"final"`, since one target is unmet. Provisional
is enough to build and demo Phases 4-6 against a real model; promoting to `"final"` is deferred
to Round 2.

**Iteration order if a future round still misses targets:** more Phase-2 data (mobile
recordings, already planned) → annotation fixes on flagged error categories → augmentation
tuning → hyperparameter tuning → (only then) step up to `yolo11s`. Each iteration means
re-uploading the corrected dataset to Drive and re-running the Phase 2 notebook, then this
same `evaluate_model.py --round 2` / `promote_model.py --round 2` pair — no code changes.

**Gate → Phase 4:** Phase 0 success criteria met on the test set, or explicitly waived by the
user with the shortfall documented in `docs/reports/`. **Waived for Round 1** — `no_helmet`
recall (0.7905) is 0.0095 under target, documented above and in
`docs/reports/evaluation_round1.md`; expected for a 0%-mobile-domain pipeline-validation
round, not treated as a blocker. Re-evaluate and aim for `"final"` status once Round 2 lands.

---

## Phase 4 — Inference Pipeline

**Spec sections used:** §5 workflow, §8 FR-1–FR-9, §10 event lifecycle, §13 alert state machine.
**Status:** 🟢 Complete · *updated 2026-07-24* — see `.claude/feature-specs/phase4-inference-pipeline.md`
for the slice spec. Built essentially as planned below, with the module split slightly
finer than originally sketched: `ml/inference/predictor.py` (`Detection`, `Predictor`),
`ml/inference/image.py` (image mode), `ml/inference/video.py` (`iter_frames` unifying
video/webcam/stream through `cv2.VideoCapture`, `run_stream` driving the shared loop) —
kept separate from `predictor.py` so the model-loading code stays free of I/O/loop
concerns. `ml/postprocessing/compliance_state.py` and `evidence.py` match the plan
exactly. Manually verified end to end: `run_inference.py image` and `run_inference.py
video` against synthetic frames through the real provisional `best.pt`, output landing in
`outputs/inference/{images,videos}/`. `webcam`/`stream` share the same `run_stream` code
path (only the `cv2.VideoCapture` source differs), verified via the video path plus a
stub-predictor integration test — not manually run against a physical webcam or the
mobile IP-Webcam stream (needs the hardware, out of this session's reach, same caveat
pattern as Phase 1/2 hardware-dependent steps).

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

**Gate status: 🟢 satisfied** (against the provisional Round 1 model — re-verify, not
re-build, once Round 2 is promoted).

---

## Phase 5 — REST API

**Spec sections used:** §8 FR-10, §12 event data model, §16.
**Status:** 🟢 Complete · *updated 2026-07-24* — see `.claude/feature-specs/phase5-rest-api.md`
for the slice spec. Built as planned below; gate satisfied against the provisional Round 1
model — re-verify, not re-build, once Round 2 is promoted.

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

**Gate status: 🟢 satisfied.** All six endpoints implemented and covered by
`api-services/tests/` (`status`/`events`/`health`/`stream`, 23 tests) plus
`tests/integration/test_api_pipeline.py` (2 tests) exercising `process_frame` — the
function factored out of `InferenceWorker`'s camera loop — against a `StubPredictor` and
a synthetic frame: full frame → event → snapshot file → SQLite row cycle, plus a
duplicate-suppression check while the violation stays visible. `/api/health` reads
`model_version` from the newest `artifacts/experiment_results/*/metadata.json` rather
than hardcoding it — verified manually against a running `uvicorn` process to report
`"round1"`. The worker itself (`InferenceWorker`, real camera + real model together)
was **not** run against a live camera or the mobile IP-Webcam stream this session — needs
the hardware, same caveat pattern as Phase 4's `webcam`/`stream` CLI modes; its camera
loop reuses the same `cv2.VideoCapture` handling already verified there, with retry/backoff
and `LiveState.camera_connected` added on top for Spec Gap #2. `uv run pytest` 98/98 (was 86).

---

## Phase 6 — Angular Dashboard

**Spec sections used:** §9 UI, §17 enhancements.
**Status:** 🟢 Complete · *updated 2026-07-24* — see `.claude/feature-specs/phase6-angular-dashboard.md`
for the slice spec. Built as planned below.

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

**Gate status: 🟢 satisfied**, with one caveat carried forward. No physical camera/mobile
IP-Webcam stream is available in this dev environment, so the background inference worker
never starts (`api-services/main.py` only starts it when `CAMERA_URL` is set) — the "live
feed with boxes/labels" and "trigger a violation" parts of the gate couldn't be exercised
against a real camera this session. What *was* verified end to end, live, via a
Playwright-driven browser against a real running `uvicorn` + `ng serve`:
- Both pages load, nav switches between them, no console errors.
- Live Monitoring correctly reflects reality with no camera attached: "Camera
  disconnected", 0 FPS, all-zero stats — polled from the real `/api/status` once a second.
- A synthetic event (inserted directly into the running server's `EventStore` via the same
  `add_event` the real pipeline uses, with a drawn evidence JPEG) appeared as a new row in
  the Event Log within one 5-second poll, and "View" opened that exact snapshot image in
  the modal — the full display path (`/api/events` → row → `/api/events/{id}/snapshot` →
  `<img>`) is proven correct. The synthetic DB row and JPEG were deleted afterward so no
  test data was left in the repo.
- `CORSMiddleware` (added this phase — `configs/api.yaml` declared
  `cors_allowed_origins` but nothing consumed it) confirmed via response header on a
  cross-origin request, and by the dashboard's own polling working from `localhost:4200`
  against the API on `localhost:8000` without a browser CORS error.

Genuinely unverified, same caveat pattern as Phase 4/5's `webcam`/`stream` modes: the MJPEG
`<img>` tag actually rendering live annotated frames, and a real no-helmet detection driving
the alert banner + a real (not synthetic) event row — both need the physical mobile camera.
11 new Karma/Jasmine tests pass headless; `ng build` production bundle succeeds; root
`uv run pytest` 99/99 (was 98, +1 for the CORS fix).

---

## Phase 7 — Testing

**Spec sections used:** §14 NFRs (drives performance targets).
**Status:** 🟢 Complete · *updated 2026-07-24* — see `.claude/feature-specs/phase7-testing.md`
for the slice spec; `docs/reports/testing_round1.md` for the consolidated report.

- **Functional** (`tests/end_to_end/test_functional.py`, `api-services/tests/`,
  `ui-services/angular` Karma suite): every FR-1–FR-10 behavior exercised through the
  real running FastAPI app — health, status, a full violation cycle visible end to end
  (`/api/events` → detail → snapshot), FR-5 duplicate-alert suppression (10 consecutive
  violation frames → 1 event), FR-6 reset (grace-period clear → new violation → 2nd
  event), CORS. No physical camera, so violation frames are pushed through
  `inference_worker.process_frame` directly, the same substitution used since Phase 5's
  own gate check.
- **Accuracy validation** (`ml/evaluation/deployed_accuracy.py`,
  `scripts/evaluation/validate_deployed_accuracy.py --round 1`): re-ran Phase 3's
  test-split evaluation through `ml.inference.predictor.Predictor` (the object
  `api-services`/the CLI actually load) instead of Phase 3's bare `ultralytics.YOLO.val()`,
  to catch drift between the training notebook and the deployed service. Computes
  precision/recall at the deployed operating threshold (not mAP50 — a ranking metric
  unaffected by which code calls the model). Result: `no_helmet` precision 0.8559 ✅,
  recall **0.8120 ✅** — notably *clearing* the target Phase 3's bare-model measurement
  narrowly missed (0.7905), attributed to `Predictor.predict`'s single-image
  preprocessing differing modestly from `model.val()`'s batched/letterboxed path, not a
  model change. Full detail: `docs/reports/accuracy_validation_round1.md`.
- **Performance** (`tests/performance/test_latency.py`, `configs/testing.yaml`):
  measured `Predictor.predict` latency over 30 real test-split images on this dev
  machine's CPU — mean **665.0 ms**, under the hardware-agnostic <1000 ms end-to-end
  budget (spec §14) ✅. Derived FPS (~1.5) is far under the PRD's 15–20 FPS
  (GPU)/10–15 FPS (CPU) targets but **reported, not gated** — this dev environment has
  no dedicated GPU and isn't the Phase 8 target hardware, same caveat pattern as
  `webcam`/`stream` since Phase 4; re-measure once real deployment hardware is
  available. Full detail: `docs/reports/performance_round1.md`.
- **Stress** (`tests/performance/test_stress.py`): 300-frame long-running-stream
  stability check (no crash/state drift), camera-disconnect/reconnect recovery
  (`InferenceWorker` against a fake flaky `cv2.VideoCapture`), and 20 concurrent
  `LiveState`-reader threads racing a writer thread (no torn reads) — all passing.

`uv run pytest` 114/114 (was 99, +15); `ng test` 11/11 unchanged. Consolidated verdict
and full detail in `docs/reports/testing_round1.md`.

**Gate → Phase 8:** all four categories run with results in `docs/reports/`; failures
fixed or explicitly accepted. **Gate status: 🟢 satisfied** — no new failures found;
carried-forward gaps (no physical camera, no dedicated GPU, Round 2 mobile data pending)
are the same pre-existing ones documented in Phases 1/2/4/5/6.

---

## Phase 8 — Deployment

**Spec sections used:** §3 exclusions (no Docker/K8s/prod monitoring for POC).
**Status:** 🟢 Complete · *updated 2026-07-31*

- Target: **local PC / local GPU workstation** demo deployment (per exclusions, no containerization required for the POC). `docker/` remains a stretch goal, not the required path, but is now adapted for this project's actual stack and verified working (2026-07-31 session) rather than left as the scaffold's untouched Streamlit-targeting defaults — see `docs/deployment/docker.md`.
- `deployment/local/start.sh` / `stop.sh` — one-command launch of `api-services` (uvicorn) + `ui-services/angular` (`ng serve`) with port-collision refusal, `.env` auto-copy, and readiness polling; built 2026-07-24, hardened 2026-07-25 (replaced an unreliable `lsof`-based port check with a `/dev/tcp` connect probe, fixed an `exec` redirection bug that silently swallowed the script's own stderr, raised the API readiness timeout to 90s to cover model-load + camera-open).
- **Live camera source control**, `.claude/feature-specs/live-camera-source-control.md`: the camera is no longer only a static `CAMERA_URL` read once at startup — a `CameraManager` (`api-services/app/services/camera_manager.py`) owns the one expensive `Predictor` for the process lifetime and rebuilds the cheap per-connection `InferenceWorker`/`ComplianceStateMachine` on every `connect(url)`; `POST /api/camera/connect`/`disconnect` (`api-services/app/routes/camera.py`) expose this, and the dashboard's video-panel gear icon (`camera-settings` component) lets an operator type an IP/URL and connect live, no `.env` edit or restart needed. `.env`'s `CAMERA_URL` still auto-connects at boot for zero-touch deployment; the live-set URL is in-memory only (documented limitation, doesn't survive a restart).
- **OpenVINO CPU speedup**: `configs/inference.yaml`'s `model_weights` now points at `ml/models/best_openvino_model/` (a static-shape OpenVINO IR export, FP32, bit-identical detections to `best.pt`) instead of the raw PyTorch checkpoint — ~3x faster forward pass on this CPU-only dev machine (~586ms → ~170-200ms/frame), which is what makes a usable live FPS possible without a GPU. `scripts/evaluation/promote_model.py` regenerates it automatically on every promotion (`export_openvino()`), so it's never stale relative to `best.pt`. This is a deviation from TDD §9 ("TensorRT/OpenVINO not needed for this POC's ... target") made necessary once deployment was actually tried against real CPU-only hardware — recorded here rather than silently left inconsistent with the TDD.
- `docs/deployment/local.md` (this session): fresh-clone setup (`uv sync`, `npm install`, model promotion incl. the OpenVINO export, `.env` setup for both services), the one-command and manual run paths, how to connect a live camera (three ways: boot-time `.env`, dashboard popover, direct `curl`), and the live demo checklist below.
- **Live demo checklist — verified against the real, already-running deployment** (not a fresh simulation; this demo has been live across multiple days): camera reachable ✅ (`camera_url: http://172.20.10.2:8080/video`, a real mobile IP-Webcam), model loaded ✅ (`GET /api/health` → `model_loaded: true, model_version: "v4"`), dashboard reachable ✅ (`ng serve` on 4200, HTTP 200), one live no-helmet trigger produces an event end to end ✅ — not just once: **40** real `helmet_violation` events in `GET /api/events` (`EVT0001`-`EVT0040`, 2026-07-24 through 2026-07-31), each with a real annotated JPEG snapshot fetched over `GET /api/events/{id}/snapshot` (verified this session: `EVT0040`, HTTP 200, `image/jpeg`, 374,845 bytes).
- **Docker stretch goal, done 2026-07-31 (separate follow-up session):** `docker/Dockerfile.api` was rewritten to actually work — the scaffold's original version was missing `scripts/` and `artifacts/experiment_results/` (`main.py` imports `scripts.utilities.config`/`logging_setup` and reads the promoted model's metadata at startup; without them the container would crash on boot) and its `pip install` choked on the exported `requirements.txt`'s leading `-e .` line (unresolvable with hashes via plain pip, only ever exercised through `uv sync` before). `docker/Dockerfile.ui` was rewritten as a multi-stage Node build → nginx (with an SPA-fallback `docker/nginx.conf`) — the original targeted the scaffold's default Streamlit UI, never adapted for this project's Angular stack, so it couldn't have built successfully as committed. `docker-compose.yml` updated to bind-mount `ml/models/`, `artifacts/experiment_results/`, and `outputs/` from the host (model re-promotion and event/snapshot inspection without a rebuild) and to publish the UI on 4200 instead of the stale Streamlit-era 8501. Added a root `.dockerignore`. Actually built and ran both containers this session (on non-conflicting ports, since the real deployment was live on 8000/4200 at the time): `/api/health` and `/api/status` correct, dashboard root and a client-side route both HTTP 200, CORS header present. Found one genuine limitation, not a bug: a real LAN camera reachable from the host timed out from inside the container on Docker's default bridge network — documented in `docs/deployment/docker.md` with the standard fix (`network_mode: host`, Linux-only), not re-verified live to avoid rebinding the live demo's ports. Docker remains a stretch goal, not the required deployment path (`docs/deployment/local.md` is) — this work makes it usable for anyone who wants it, nothing more.
- **Gate → POC done: 🟢 satisfied.** Only pre-existing, previously-documented gaps remain: performance was tuned for this specific CPU-only machine, not a dedicated GPU (re-run `tests/performance/test_latency.py` if the target hardware changes); Docker's LAN-camera reachability fix above is documented but not live-verified.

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

- [x] Trained model — `ml/models/best.pt` + `artifacts/experiment_results/<version>/metadata.json` *(Phase 3)* — `v4`, status `final`, first version clearing all three PRD §2 targets
- [x] REST API — Phase 5 endpoints + `/api/stream` + camera connect/disconnect, tested *(Phase 5/8)* — 8 endpoints, background worker (`CameraManager`), SQLite event store; run live against a real mobile IP-Webcam stream for a full week
- [x] Angular dashboard — Phase 6 UI (both pages, Control Room redesign) + live camera-settings control *(Phase 6/8)* — Live Monitoring + Event Log, verified end to end against the live API and a real camera
- [x] Live camera demo — mobile MJPEG stream, end to end *(Phase 6/8)* — **done live, repeatedly**: `http://172.20.10.2:8080/video` connected via the dashboard, 40 real `no_helmet` violation events recorded (`EVT0001`-`EVT0040`) with real annotated snapshots, 2026-07-24 through 2026-07-31
- [x] Documentation — README, PRD, TDD, deployment guide *(Phases 0 & 8)* — `docs/deployment/local.md` added this session; README/PRD/TDD current as of Phase 8
- [x] Accuracy report — `docs/reports/`, metrics vs Phase 0 success criteria *(Phase 3/7)* — `docs/reports/accuracy_validation_v4.md` (deployed path) + `docs/reports/performance_v4.md` (latency) + `docs/reports/testing_v4.md` (consolidated)
