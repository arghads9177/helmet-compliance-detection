# Dataset Provenance

See `docs/workflow/dataset_plan.md` for the full plan. This file records what was
actually built and where it came from.

## Version `helmet-dataset-v2` (superseded by `v4`, see below) — GitHub helmet subset

**Status: built and trainable.** Validated, deduplicated, human-reviewed in Label Studio,
QC'd clean, and split into train/val/test. Feeds Phase 2 Round 1. Machine-readable detail
lives in `data/metadata/dataset_info.json`.

### Source

- **Dataset:** a hand-picked subset of a public **GitHub** helmet dataset. The filename
  families in `data/raw/images/` — `000000.jpg`, `part2_*.jpg`, `PartA_*.jpg`,
  `PartB_*.jpg` — identify it as SHWD ("Safety Helmet Wearing Dataset",
  https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset) or a derivative of it.
- **What was stored:** 654 images, selected by hand by the user (no subset script
  involved). **Images only** — the source's Pascal-VOC annotations (`hat` = helmeted head,
  `person` = bare head) were not stored, so this dataset's classes come from human review
  rather than from the source labels.
- **Local path:** `data/raw/images/`.

### Intake validation (2026-07-22)

`scripts/validation/validate_raw_images.py`, report at
`data/metadata/raw_image_validation.json`:

- 654 images scanned — **0 corrupt**, 0 zero-dimension. (The check decodes each file fully,
  not just its header: `Image.verify()` alone passes truncated JPEGs that then fail during
  training.)
- **7 duplicate groups → 8 files removed, 646 usable images:**
  - 2 exact (byte-identical, SHA-256): `001368.jpg` ≡ `000245.jpg`,
    `part2_000506.jpg` ≡ `part2_000311.jpg`.
  - 5 near-duplicate (identical perceptual hash): `000292.jpg` ≡ `000012.jpg`;
    `000588.jpg`, `001351.jpg` ≡ `000050.jpg`; `000958.jpg` ≡ `000540.jpg`;
    `PartA_00022.jpg` ≡ `PartA_00011.jpg`; `part2_000319.jpg` ≡ `part2_000013.jpg`.
  - Every near-duplicate pair was inspected by eye before removal — all were the same
    photograph at a different resolution or crop, not merely similar scenes.
- Removed files were **quarantined**, not deleted: `data/interim/rejected/duplicates/`.

### Pre-annotation (2026-07-22)

`scripts/annotation/auto_label_persons.py` → `data/interim/auto_labels/`, report at
`data/metadata/auto_label_report.json`, git commit `2ca6fc3`:

1. `yolo11n.pt` (COCO pretrained, Ultralytics 8.4.102, from `artifacts/pretrained/`)
   person detection, class 0 at confidence ≥ 0.4, boxes clipped to image bounds.
2. No source annotations were available, so every person box was written with the
   fallback class `no_helmet`.

Result: **646 images, 2,508 person boxes, 13 images with no detections** (currently empty
labels). Boxes are the automation's real contribution here; **the classes are not** — an
unchanged box after review is a guess, not a confirmation. All 646 images are listed in
`auto_label_report.json` → `images_without_helmet_signal` for exactly that reason.

*Optional accelerator:* if SHWD's `Annotations/*.xml` are ever placed in
`data/raw/annotations/`, re-running with `--source-annotations data/raw/annotations`
classifies each person box geometrically (a `hat` box centred in the upper 30% of the
person box → `helmet`) using `ml/preprocessing/relabel_person_boxes.py`.

### Human review — complete (2026-07-23)

Label Studio, project `helmet-review-v2` (id 4), one project over all 646 images —
click-path in `docs/workflow/label_studio_review.md`. Annotation policy per spec §6.4:
helmet in hand → `no_helmet`; facing away with a visible helmet → `helmet`; truncated
person annotated only when head and torso are visible; a genuinely empty scene submitted
with no boxes as a background negative.

**All 646 tasks reviewed, 0 skipped.** Exported to
`data/interim/label_studio/review_tasks.json` and converted back to YOLO via
`scripts/annotation/label_studio_to_yolo.py --require-all-reviewed` →
`data/interim/reviewed_labels/`.

Post-review counts: **1,415 `helmet` boxes, 1,036 `no_helmet` boxes, 6 background
images** — 57.7%/42.3% class balance, comfortably inside the ≥65/35 target (better than
the rejected v1 build's 67.1/32.9).

### QC (2026-07-23)

- `scripts/validation/qc_annotations.py` — clean: 0 invalid boxes, 0 degenerate boxes,
  0 out-of-range classes, 0 duplicate annotations, 0 malformed lines (646 files,
  2,451 boxes).
- `scripts/validation/validate_dataset.py`, run per split after assembly — clean on
  train/val/test: 0 corrupted, 0 zero-dimension, 0 missing/orphan labels, 0 duplicate
  groups.

### Split & assembly (2026-07-23)

`scripts/dataset_split/split_dataset.py` — 80/10/10, seed 42, stratified by each image's
class composition (`helmet_only` / `no_helmet_only` / `mixed` / `background`) so val and
test aren't starved of `no_helmet` examples. Result:

| split | images | helmet | no_helmet | background |
|---|---|---|---|---|
| train | 516 | 1,130 | 839 | 4 |
| val | 65 | 158 | 80 | 1 |
| test | 65 | 127 | 117 | 1 |
| **total** | **646** | **1,415** | **1,036** | **6** |

Written to `data/processed/{images,labels}/{train,val,test}/` + `dataset.yaml`,
`data/metadata/splits/image_splits.csv`, and `data/metadata/statistics.csv`.

### Known gaps

`data/metadata/dataset_info.json` → `known_issues` is the single source of truth. In
short: 646 images is under the spec's 1,500–3,000 target (a deliberate trade of size for a
fully reviewed set); background negatives are 0.9% (6/646), far under the 5–10% target,
since the source is almost entirely people-present images; and the mobile-recording
domain share is still 0%.

## Version `helmet-dataset-v1` (Kaggle bootstrap) — removed 2026-07-22

Built from **"Safety Helmet and Reflective Jacket"** (Kaggle user `niravnaik`,
https://www.kaggle.com/datasets/niravnaik/safety-helmet-and-reflective-jacket): 1,200
images relabeled from equipment boxes to person boxes by a person detector plus a
helmet-zone geometry rule. After reviewing those auto-generated labels the user rejected
the dataset for training, and all of it was deleted from the repo — `data/raw/kaggle_helmet/`,
the assembled `data/processed/` tree, its split lists, and the three Kaggle-only scripts
(`select_kaggle_subset.py`, `assemble_kaggle_dataset.py`, `relabel_cli.py`). It is fully
re-downloadable from the URL above if ever wanted back.

The version string `helmet-dataset-v1` is **retired, not reused**: the current dataset is
`v2` so that no trained model's `metadata.json` can point at an ambiguous version.

## Version `helmet-dataset-v4` (current) — v3 + Round 2 mobile recordings combined

**Status: built and trainable.** 13 real clips received in `data/raw/videos/`
(`video_1.mp4`–`video_13.mp4`), processed, human-reviewed, and combined with
`helmet-dataset-v3` — the first version with real mobile-domain data. Full detail:
`docs/workflow/dataset_plan.md` §Round 2, `.claude/feature-specs/phase1-round2-mobile-videos.md`,
machine-readable record in `data/metadata/dataset_info_v4.json`.

- **Combined counts:** 1,054 images (747/144/163 train/val/test), 1,499 `helmet` /
  1,172 `no_helmet` boxes, 117 background images (11.1%). Majority class fraction 0.561;
  mobile-domain share 39.0%.
- **Built by:** `scripts/dataset_split/combine_datasets.py` (new) — copies
  `helmet-dataset-v3` wholesale (its own split untouched) and assembles Round 2's
  reviewed frames (split by `split_by_video.py`, session-based) into the same
  `data/processed_v4/`; then `scripts/preprocessing/balance_background_frames.py` (new)
  caps the train background share.
- **Rebuilt once, same day**, after review found the first build had (1) all three
  hardhat clips in train — no mobile `helmet` data in val/test to measure against — and
  (2) 22.3% background in train. Both fixed via session pinning and background
  balancing; see `docs/workflow/dataset_plan.md` §Round 2.
- **Validation:** `validate_dataset.py` clean on **all three** splits.
- **Known ceiling:** all 115 mobile `helmet` boxes come from three clips in one room
  with ~2–3 people and one white hardhat — domain-matched for camera/scene, not for
  helmet variety. See `dataset_info_v4.json` → `known_issues`.
- **Not yet done:** re-training (`notebooks/02_training.ipynb`, img_size 960) and the
  head-reliance / evaluation / promotion gates — this is a data-engineering artifact,
  not yet a trained model version.

### Round 2 — mobile camera recordings (review complete, feeding v4)

13 real clips received in `data/raw/videos/` (`video_1.mp4`–`video_13.mp4`) and run
through the full data-engineering pipeline. Full detail:
`docs/workflow/dataset_plan.md` §Round 2, `.claude/feature-specs/phase1-round2-mobile-videos.md`.

- **Source:** two content families, both kept at the user's explicit confirmation —
  `video_1`–`10` (1080×1920, indoor/domestic, no PPE — contributes `no_helmet`/bare-head
  diversity and background-negative frames) and `video_11`–`13` (478×850, person walking
  in an unfinished room wearing a hardhat — on-domain `helmet` examples).
- **Extraction:** `scripts/preprocessing/extract_mobile_video_frames.py`, every 5th frame
  → 3,546 frames, `data/metadata/round2_frame_extraction.json`.
- **Thinning:** `scripts/preprocessing/thin_video_frames.py`, per-session sequential
  perceptual-hash dedup (min-distance 10) → **508 kept**,
  `data/metadata/round2_frame_selection.json`.
- **Pre-annotation:** `scripts/annotation/auto_label_heads.py`, using the deployed
  head-level model (`ml/models/best.pt`, `helmet-dataset-v3`) at conf 0.35 → 121 `helmet`
  / 210 `no_helmet` boxes, 203/508 images with no detections (expected — background
  frames plus exactly the out-of-domain misses this round exists to fix),
  `data/metadata/round2_auto_label_report.json`.
- **Review task file:** `data/interim/label_studio/round2_review_tasks.json` (508 tasks).
- **Annotation scheme:** head-level per `docs/workflow/head_annotation_guide.md`, not the
  full-person definition this dataset's v2 build used.
- **Human review:** complete (2026-07-29), Label Studio project
  `helmet-review-round2-mobile` (id 6) — 508/508 reviewed, 0 skipped. Exported and
  converted via `label_studio_to_yolo.py --require-all-reviewed` →
  `data/interim/round2_reviewed_labels/`. QC clean (508 files, 324 boxes, 0 issues);
  class balance: helmet 115 / no_helmet 209 / background 204 (majority fraction 0.645).
- **Split:** `scripts/dataset_split/split_by_video.py` (session-based, seed 42) with four
  sessions pinned (`video_1=val`, `video_12=val`, `video_7=test`, `video_13=test`) so each
  split holds both a hardhat clip and a domestic clip → 9 train / 2 val / 2 test sessions
  = 331/79/98 frames, `data/metadata/splits/round2_splits.csv`.
- **Background balancing:** 97 of the 508 frames were surplus train background and were
  dropped from the assembled dataset (they remain in `data/interim/`, so a different
  ratio can be rebuilt without redoing review).
- **Combined into `helmet-dataset-v4`** — see that section above.
