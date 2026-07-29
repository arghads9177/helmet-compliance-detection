# Dataset Plan — Helmet Compliance Detection

Source: `docs/helmet-compliance-poc-spec.md` §6. Tracked against
`docs/implementation-plan.md` Phase 1.

## Classes

**Superseded (2026-07-25) — see `docs/workflow/head_annotation_guide.md`.** The
full-person box definition below produced a classifier keyed on torso/clothing/pose
rather than the head (measured: 47.5% of correctly-detected boxes kept their label with
the helmet region completely erased). `helmet-dataset-v3` re-annotates at **head level**;
the table below documents `helmet-dataset-v2` and earlier only.

| ID | Name | Definition |
|---|---|---|
| 0 | `helmet` | Full-person box, helmet worn on head (incl. facing away with helmet visible) |
| 1 | `no_helmet` | Full-person box, no helmet on head — includes helmet carried in hand/under arm |

One bounding box per visible person, covering the entire person (not the equipment).
Truncated persons at the frame edge are annotated only if head and torso are visible.
Reflective jackets / other PPE are not annotated.

## Source Strategy

| Round | Source | Purpose | Status |
|---|---|---|---|
| 1 | Hand-picked subset of a public **GitHub** helmet dataset (SHWD-style), 646 images | First trainable, human-reviewed dataset | 🟡 Pre-annotated; human review in progress |
| 2 | Mobile phone recordings (same camera as inference) | Domain-matched data for the final demo model | 🔴 Not started — requires a physical recording session |

**Superseded (2026-07-22):** the Kaggle "Safety Helmet and Reflective Jacket" bootstrap
was dropped after its auto-generated labels were reviewed and judged not worth
correcting. Everything Kaggle-derived was deleted from `data/` and `scripts/`; the
dataset remains re-downloadable from the URL kept in `data/README.md`. The auto-labeled
build it produced (`helmet-dataset-v1`) no longer exists — the version string is retired
rather than reused, so no model can cite it ambiguously.

## Round 1 — GitHub Helmet Subset

- **Images:** 654 stored by hand in `data/raw/images/`; filename families
  (`000000.jpg`, `part2_*`, `PartA_*`, `PartB_*`) identify the source as SHWD ("Safety
  Helmet Wearing Dataset") or a derivative. **No annotations were stored with them**, so
  every class assignment is the reviewer's, not the source's.
- **Intake validation:** `scripts/validation/validate_raw_images.py` — corrupt/truncated
  files (header check *and* a full decode), zero-dimension images, exact duplicates
  (SHA-256) and near duplicates (perceptual hash). Result: 0 corrupt, 7 duplicate groups,
  8 files quarantined to `data/interim/rejected/`, **646 usable images**. Report:
  `data/metadata/raw_image_validation.json`.
- **Pre-annotation:** `scripts/annotation/auto_label_persons.py` — `yolo11n.pt` (COCO)
  person detection at `conf ≥ 0.4`, boxes clipped to image bounds, written as YOLO labels
  to `data/interim/auto_labels/`. Boxes are the part that is slow to draw and quick to
  verify; classes are the opposite, so the boxes are automated and the classes are left to
  the reviewer. Every box is pre-set to `no_helmet` (see below).
  - If the source's own head-level annotations are ever added to
    `data/raw/annotations/` (Pascal-VOC `.xml` or YOLO `.txt`), re-running with
    `--source-annotations data/raw/annotations` classifies each person box geometrically —
    a `hat`/`helmet` box centred in the upper 30% of the person box → `helmet`, else
    `no_helmet` — via the already-tested `ml/preprocessing/relabel_person_boxes.py`.
    That turns review into confirmation rather than assignment.
  - **Why the fallback default is `no_helmet`:** an unfixed box then shows up as a *visible*
    false alarm in the demo instead of a silently missed violation.
- **Human review:** Label Studio, one project over the full 646-image set —
  `docs/workflow/label_studio_review.md`. The split is applied after review, so there is
  nothing per-split to keep aligned during it.
- **Class balance:** measured after review with
  `scripts/validation/class_balance_audit.py`. The source skews strongly toward
  helmet-wearing workers, so `no_helmet` is the class expected to fall short of the 65/35
  target and the one to supplement if it does.
- **Background negatives:** images the reviewer leaves with no boxes. Hard negatives
  (unattended helmets, hi-vis on hooks, mannequins, posters) are preferred over
  empty scenes; measured from `data/metadata/statistics.csv` after the split.
- **Split:** `scripts/dataset_split/split_dataset.py`, stratified by each image's class
  composition (`helmet_only` / `no_helmet_only` / `mixed` / `background`), seeded, into
  `data/processed/{images,labels}/{train,val,test}/` at 80/10/10.

## Round 2 — Mobile Camera Recordings

**Status (2026-07-29): human review complete, combined into `helmet-dataset-v4`.**
Full plan and rationale in
`.claude/feature-specs/phase1-round2-mobile-videos.md`. The user supplied 13 real clips
directly in `data/raw/videos/` (not the originally-sketched
`data/raw/mobile_recordings/<date>_session<N>_clip<NN>.mp4` path — `data/raw/` is
immutable, so the videos were left where placed rather than renamed).

**Annotation scheme:** head-level, per `docs/workflow/head_annotation_guide.md` — Round 2
was originally planned against full-person boxes, but that definition is superseded
project-wide by the `helmet-dataset-v3` re-annotation
(`.claude/feature-specs/head-level-reannotation.md`). Class IDs (`helmet`=0,
`no_helmet`=1) are unchanged.

**Source clips:** 13 clips, ~592s total, two resolution families —
`video_1`–`video_10` (1080×1920, indoor/domestic content, confirmed intentional by the
user: contributes `no_helmet`/bare-head diversity and much-needed background-negative
frames) and `video_11`–`video_13` (478×850, person walking in an unfinished/
under-construction room wearing a hardhat — the clearest on-domain `helmet` examples).

**Pipeline run (all automated steps, `scripts/preprocessing/`
`scripts/annotation/`):**

| Step | Script | Result |
|---|---|---|
| Extract (every 5th frame, ~6fps) | `extract_mobile_video_frames.py` | 3,546 frames across all 13 clips, 0 failures — `data/metadata/round2_frame_extraction.json` |
| Thin (per-session sequential phash dedup, min-distance 10) | `thin_video_frames.py` | 3,546 → **508 kept**, motion-adaptive per clip (static clips collapse hard, e.g. `video_10` 387→9; clips with real movement keep more, e.g. `video_7` 191→68) — `data/metadata/round2_frame_selection.json` |
| Pre-annotate (deployed `ml/models/best.pt`, v3 head-level, conf 0.35 — below the 0.5 deployed operating threshold, favoring recall for a reviewer starting point) | `auto_label_heads.py` | 121 `helmet` boxes, 210 `no_helmet` boxes, 203/508 images with zero detections (expected: many are background frames or exactly the out-of-domain misses this round exists to fix) — `data/metadata/round2_auto_label_report.json` |
| Label Studio task generation | `yolo_to_label_studio.py` (reused unchanged) | 508 tasks, `data/interim/label_studio/round2_review_tasks.json` |

**Human review:** completed 2026-07-29 in Label Studio, project
`helmet-review-round2-mobile` (id 6) — 508/508 tasks reviewed, 0 skipped. Exported,
converted back to YOLO (`data/interim/round2_reviewed_labels/`), QC clean (0 issues, 508
files, 324 boxes), class balance within target (majority fraction 0.645).

**Split and combine (2026-07-29):** built, then **rebuilt the same day** after review
found two defects in the first attempt. Both are worth recording, since both were
invisible in the headline counts:

1. *All mobile helmet data landed in train.* The random session split sent all three
   hardhat clips (`video_11/12/13`) to train, leaving val and test with **zero**
   mobile-domain `helmet` examples — so there was no way to measure whether the model
   learned them, defeating the point of collecting domain-matched data. Fixed by adding
   `--pin-session NAME=SPLIT` to `split_by_video.py` and pinning `video_1=val`,
   `video_12=val`, `video_7=test`, `video_13=test`. Every split now has both a hardhat
   clip and a domestic clip.
2. *Background images reached 22.3% of train* — roughly 2× the conventional ~10%, and
   pushing on recall, the metric this project is closest to failing (v3 `no_helmet`
   recall 0.7909 vs a 0.80 target). Fixed by new
   `scripts/preprocessing/balance_background_frames.py`, which caps the background share
   and picks which frames to keep by farthest-point sampling on perceptual hash — so
   distinct scenes survive and redundant views of the same empty room are what get
   dropped. Train: 189 → 89 background (22.3% → 11.9%), drops concentrated in
   `video_8` (55), `video_9` (23), `video_10` (5). val/test left alone deliberately:
   there, background frames measure the false-alarm rate.

Final **`helmet-dataset-v4`** (`data/processed_v4/`), assembled by
`scripts/dataset_split/combine_datasets.py`: **1,054 images** (747/144/163
train/val/test), 1,499 `helmet` / 1,172 `no_helmet` boxes, 117 background (11.1%),
mobile-domain share 39.0%. `validate_dataset.py` **clean on all three splits**.

Mobile-domain coverage per split (`helmet` / `no_helmet` boxes): train 46/106,
val 41/27, test 28/76.

> **Read the domain share with care.** 39% of images are mobile-domain, but all 115
> mobile `helmet` boxes come from three clips in *one room* with ~2–3 people and a single
> white hardhat. The set is domain-matched for camera/scene/lighting, not for helmet
> variety or location — the dataset's real ceiling. More hardhat footage (different
> people, helmets, locations) is the highest-value next collection task. Full detail:
> `data/metadata/dataset_info_v4.json` → `known_issues`.

**Next:** upload `data/processed_v4/` to Drive and re-run `notebooks/02_training.ipynb`
(img_size 960, per `configs/training_v3.yaml`), then
`scripts/evaluation/head_reliance_test.py` (the primary acceptance gate for this
project, not mAP) and the standard evaluate/promote pair.

## Edge Cases Covered

Per spec §6.3/§6.4: helmet carried in hand → `no_helmet`; person facing away with
helmet visible → `helmet`; partial occlusion; multi-person scenes; truncated persons at
frame edge (skip unless head+torso visible). When the geometric classification path is
used, the upper-30%-of-box zone check naturally produces `no_helmet` for the
"helmet in hand" case, since a hand-held helmet's box centre falls below the zone.

## Targets (spec §6.7)

| Property | Target | Status |
|---|---|---|
| Total annotated images | 1,500–3,000 | **646** — deliberately under target: a small, human-reviewed set was chosen over a large auto-labeled one |
| Class balance | ≥ 65/35 | Unknown until review completes |
| Background negatives | 5–10% | Set by review; measured after the split |
| Round-2 domain share | 30–40% | 0% — mobile recordings not started |

Two of the four targets are knowingly unmet at this size, which is why Phase 2's first
training pass on this set is expected to behave like the spec §6.2 Round-1 run —
a working pipeline and a usable first model, with the mobile-recording round still the
route to the final demo model.
