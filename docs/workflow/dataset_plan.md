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

## Round 2 — Mobile Camera Recordings (not started)

Requires a physical recording session with the same camera/phone used for inference:

- 10–15 clips, 1–2 min each, people walking in/out of frame, with/without helmets,
  varying distance/angle/lighting.
- Hard cases: helmet in hand, facing away, partial occlusion, multi-person scenes.
- Store to `data/raw/mobile_recordings/<date>_session<N>_clip<NN>.mp4`.

Tooling ready for when recordings exist:

- `scripts/preprocessing/extract_frames.py` — every 5th frame (high movement) / every
  10th frame (low movement), output named `<session>_frame%06d.jpg`.
- Annotate in Label Studio (video interpolation) — manual.
- `scripts/dataset_split/split_by_video.py` — splits by session so no clip straddles
  train/val/test. **Frames never go through `split_dataset.py`**: adjacent frames are
  near-duplicates and would leak across splits.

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
