# Phase 1 Round 2 — Mobile Video Data Preparation

## Context

`docs/workflow/dataset_plan.md` names **"Round 2"** the mobile-camera-recordings track
(distinct from the head-level re-annotation, which was named `helmet-dataset-v3` precisely
to avoid colliding with this term — see `.claude/feature-specs/head-level-reannotation.md`
§Naming). Round 2 has been "not started" since Phase 1 closed on 2026-07-23; the user has
now supplied 13 real clips in `data/raw/videos/` (not `data/raw/mobile_recordings/`, the
path the plan sketched — `data/raw/` is immutable, so the videos stay where they were
placed rather than being renamed/moved).

**Annotation scheme:** head-level, per `docs/workflow/head_annotation_guide.md` — this
supersedes the full-person definition Round 2 was originally planned against. `helmet` /
`no_helmet` class IDs are unchanged (0/1), so no downstream code changes.

## Video assessment (done before writing this spec)

`ffprobe` + sampled frames across all 13 clips:

| Clips | Resolution | Duration | Content |
|---|---|---|---|
| `video_1`–`video_10` | 1080×1920 | 25–125s (10 clips, ~467s total) | Indoor domestic footage, people in ordinary clothing, no PPE. Confirmed intentional by the user (not accidental). |
| `video_11`–`video_13` | 478×850 | 12–15s (3 clips, ~42s total) | Person walking in an unfinished/under-construction room wearing a white safety helmet — on-domain content. |

Total ≈ 592s across 13 clips, ~16,300 native frames at ~30fps (`r_frame_rate` 359/12).

Both families are useful, for different reasons:
- `video_11`–`13` are the clearest on-domain positive examples (`helmet` class, real
  handheld-camera motion blur/angle).
- `video_1`–`10` contribute `no_helmet` diversity (bare heads, everyday indoor lighting)
  and — importantly — **background-negative frames** (stretches with nobody in frame),
  which the dataset has been short on since v2 (background negatives 2.0% vs the 5–10%
  target, per `data/metadata/dataset_info_v3.json`).

The two resolution families are not resized to match — training already runs at a fixed
`img_size` (960 for v3-style head boxes), so mixed source resolution is not a blocker.

## Pipeline (automatable portion)

Mirrors the Round 1 / v3 pattern: automate extraction, dedup, and pre-annotation; stop at
the human review gate, since review needs a person.

1. **Extract** — `scripts/preprocessing/extract_mobile_video_frames.py`, a batch wrapper
   around the existing (unmodified) `scripts/preprocessing/extract_frames.py`. Every 5th
   frame (~6fps) from every clip, per spec §6.3's "high movement" default — safe over
   "low movement" (10th) since these are all handheld, not tripod-mounted. Written to
   `data/interim/extracted_frames/` (flat, one dir, filenames
   `<video_stem>_frame%06d.jpg` — matches what `split_by_video.py` already expects).
   This intentionally over-collects; redundancy is removed in step 2, not by guessing a
   perfect rate per clip up front.

2. **Thin** — `scripts/preprocessing/thin_video_frames.py`, new. At 6fps, consecutive
   extracted frames of slow or paused motion are near-duplicates — the raw extract count
   (~3,500 frames) is far more than worth hand-reviewing. Reuses the perceptual-hash
   approach already established in `scripts/validation/validate_raw_images.py`, but
   applied *sequentially per session* rather than as unordered group-dedup: walk each
   session's frames in order, always keep the first, keep each subsequent frame only if
   its phash Hamming distance from the **last kept frame in that session** exceeds
   `--min-distance`. This is a motion-adaptive selector — a static stretch collapses to
   one kept frame, a stretch with someone walking in/out keeps many — without having to
   classify each clip's motion level by hand. Output:
   `data/interim/round2_selected_frames/`, report
   `data/metadata/round2_frame_selection.json` (extracted vs. kept counts per session).

3. **Pre-annotate** — `scripts/annotation/auto_label_heads.py`, new. Round 1 pre-annotated
   with a generic COCO person detector because no head-level detector existed yet. That's
   no longer true: `ml/models/best.pt` (promoted v3, head-level) is a real detector for
   exactly this class scheme. Run `ml.inference.predictor.Predictor` directly over each
   selected frame (not through `configs/inference.yaml`'s deployed 0.5 operating
   threshold — pre-annotation wants **recall over precision**, since a reviewer deletes a
   spurious box in one click but a missing box means drawing one from scratch; default
   `--conf-threshold 0.35`, matching Round 1's auto-labeling conf). Output YOLO labels to
   `data/interim/round2_auto_labels/`, report
   `data/metadata/round2_auto_label_report.json`.

4. **Label Studio tasks** — reuse `scripts/annotation/yolo_to_label_studio.py` unchanged:
   ```
   uv run python -m scripts.annotation.yolo_to_label_studio \
     --images data/interim/round2_selected_frames \
     --labels data/interim/round2_auto_labels \
     --document-root data/interim \
     --class-names data/metadata/class_names.txt \
     --output data/interim/label_studio/round2_review_tasks.json
   ```
   New Label Studio project (e.g. `helmet-review-round2-mobile`), same class config as
   v3's `helmet-review-v3-head`.

## Manual gate — stop here

**Human review in Label Studio is the finalization step**, same as every prior round —
correcting the pre-annotations against `docs/workflow/head_annotation_guide.md`'s rules
(caps/bare heads → `no_helmet`, tight head box, occlusion handling), then exporting via
`scripts/annotation/label_studio_to_yolo.py --require-all-reviewed`.

Not run in this session (needs a human): the review pass itself. Everything up to
generating the review task file is automatable and done here.

## After review (not part of this slice, recorded for continuity)

1. `scripts/validation/qc_annotations.py` + `class_balance_audit.py` on the reviewed
   labels.
2. `scripts/dataset_split/split_by_video.py` — **by session, never `split_dataset.py`**
   (adjacent frames of one clip would leak across splits).
3. Combine with `helmet-dataset-v3` (or build a new versioned combination,
   `helmet-dataset-v4`) and update `data/metadata/dataset_info*.json`.
4. Re-train (`configs/training_v3.yaml`-style, img_size 960) and re-run
   `scripts/evaluation/head_reliance_test.py` + the standard evaluation/promotion pair.

## Tests

- `tests/integration/test_thin_video_frames.py` — sequential-keep logic: first frame
  always kept, near-duplicate frames dropped, a big phash jump (simulating someone
  entering frame) kept, independent per session.
- Unit test for `auto_label_heads.py`'s detection→YOLO-label conversion against a stub
  `Predictor`-shaped detections list (no real model load in the test).
- `scripts/preprocessing/extract_mobile_video_frames.py`'s aggregation logic tested
  against tiny synthetic videos written with `cv2.VideoWriter` in a tmp dir.
