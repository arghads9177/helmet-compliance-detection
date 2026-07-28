# Head-Level Re-Annotation Plan — `helmet-dataset-v3`

## Context

### The problem

Round 1 (`artifacts/experiment_results/round1/metadata.json`) reports a healthy mAP50 of 0.8929, but the deployed model flip-flops on individual people between frames — most visibly on a cloth cap — with high confidence on both sides of the flip.

Diagnostic work on the test split established the cause, and it is not a threshold, a tracking gap, or a domain-shift issue alone:

**1. Every box is a full-person box, and the class signal is a small minority of it.**
`data/metadata/dataset_info.json` records the provenance: `scripts/annotation/auto_label_persons.py` ran `yolo11n.pt`'s COCO *person* class at conf 0.4, producing 2508 person boxes with `default_class: no_helmet`, human-reviewed down to 2451. The source's own head-level annotations were never stored (`annotations_included: false`).

Measuring the head region with a pose model over 226 training-split persons:

| | median | p10 |
|---|---|---|
| head-region height / person-box height | 0.303 | 0.195 |
| **head-region area / person-box area** | **14.9%** | **6.3%** |

85–94% of every box's pixels are identical between `helmet` and `no_helmet`.

**2. The model provably is not reading the head.** Blanking the top 30% of every correctly-detected ground-truth box on the test split — erasing the helmet entirely:

| outcome | count | share |
|---|---|---|
| class **unchanged** | 97 | 47.5% |
| box disappeared | 76 | 37.3% |
| class flipped | 31 | 15.2% |

Mean confidence change where the class survived: **only −0.183**. Of boxes still detected at all, **76% (97/128) keep their label with the helmet region completely erased.** The classifier is keyed on torso, clothing, pose and scene.

This is the flicker mechanism: with the decision resting on body appearance, small pose/lighting/motion changes slide body features across the boundary, and because the head was never the evidence, confidence stays high while the label flips.

**3. Resolution is not the fix.** Error by box scale (√area × 640) falls sharply with size — 63.6% under 60px down to 8.3% at 160–260px — but that is *recall*. Wrong-class error alone is flat-to-rising: 4.3%, 4.2%, **8.2%** across the three largest bands. Class confusion is semantic, not resolution-bound.

**4. Filtering to single-person images was considered and rejected.** Error by persons-per-image is non-monotone (1→0.0%, 2–3→23.9%, 4–6→9.2%, 7+→21.1%) and confounded with box size (median scale falls 477px→147px). Controlling for size in the 60–160px band the effect *reverses*: 1–3 persons 45.5% error vs 4+ persons 20.8%. Only 107 of 646 images are single-person, so filtering would discard 83% of images and 95.6% of boxes — including the entire small-object regime where recall is actually failing.

### Intended outcome

Re-annotate at **head level**, keeping all images including crowded ones. This raises per-box signal density from ~15% to ~100% and removes the body shortcut *structurally* — there is no torso left in the box to key on. This is stronger than adding data, because more person-box data would only teach the shortcut better.

**Downstream needs zero changes.** `ml/postprocessing/compliance_state.py` is presence-based ("is ≥1 `no_helmet` box visible this frame"); head boxes satisfy that contract identically. No API, UI, or state-machine work. Class names stay `helmet`/`no_helmet`, so the `OUTPUT_CLASS_IDS`/`CLASS_NAMES` constants duplicated in `ml/preprocessing/relabel_person_boxes.py`, `scripts/dataset_split/split_dataset.py` and `scripts/validation/class_balance_audit.py` all stay correct as-is.

### Naming

`docs/workflow/dataset_plan.md` and `docs/implementation-plan.md` already use "Round 2" for two different things (mobile data capture; the combined training round). This work is **neither** — refer to it as the **head-level re-annotation** producing **`helmet-dataset-v3`**, and keep mobile capture as a separate, still-pending track.

### Decisions taken

- **Head box definition**: SHWD-style tight head box — top of helmet/hair to chin/jawline, ear to ear. Shoulders excluded. Chosen so recovered SHWD boxes need no geometric adjustment.
- **Unmatched images**: recover automatically what matches, hand-annotate only the remainder. Keep all 646.
- **Versioning**: build `helmet-dataset-v3` alongside v2. v2 stays intact so head-level vs person-level can be A/B'd on the same images.

---

## Phase A — Recover SHWD annotations

Your raw filename families match SHWD exactly (400× `000000.jpg`, 159× `part2_N`, 57× `PartB_N`, 27× `PartA_N`, 3× `.JPG`), and SHWD annotates **at head level**: `hat` = helmeted head, `person` = bare head. `data/raw/annotations/` is empty because the XMLs were never stored — not because they're unavailable. There is no existing fetch script anywhere in the repo, so this is new tooling.

**New: `scripts/annotation/fetch_shwd_annotations.py`**

```
--repo-url  default https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset
--images    data/raw/images
--output    data/raw/annotations
--report    data/metadata/shwd_annotation_recovery.json
--work-dir  data/interim/shwd_download
```

- Sparse-checkout or download only `VOC2028/Annotations/` (images are hosted off-repo and are not needed).
- Match by filename stem against `data/raw/images/`; case-insensitive to cover the 3 `.JPG` files.
- Copy matched XMLs into `data/raw/annotations/`.
- Report `{matched: [...], unmatched: [...], counts: {...}}`.

**Manual gate A1 — verify class semantics before trusting the mapping.** Render 20 sampled images with recovered boxes overlaid and confirm by eye that boxes are head-level and that `hat`/`person` mean helmeted/bare head. The `hat`→`helmet`, `person`→`no_helmet` mapping is documented in `parse_voc_annotation_file`'s docstring but has never been exercised against real files in this repo. Do not proceed until confirmed.

## Phase B — Convert VOC heads → YOLO

**New: `scripts/annotation/voc_heads_to_yolo.py`**

```
--images       data/raw/images
--annotations  data/raw/annotations
--output       data/interim/head_labels
--report       data/metadata/head_label_conversion.json
```

Reuse, do not reimplement, from `ml/preprocessing/relabel_person_boxes.py`:
- `parse_voc_annotation_file(path, keep_names={"hat", "person"})` — returns `(name, Box)` pairs in absolute pixels
- `clip_box(box, w, h)`
- `to_yolo_label_line(class_name, box, img_w, img_h)` and `write_yolo_labels(...)` — `OUTPUT_CLASS_IDS` is already `{"helmet": 0, "no_helmet": 1}`

Map `hat`→`"helmet"`, `person`→`"no_helmet"`. Read image dimensions with PIL rather than trusting VOC's `<size>` element, and record any disagreement between the two in the report — a size mismatch means the XML belongs to a different resolution of the image and the boxes would be silently wrong.

Skip the person-detector and helmet-zone steps entirely (`filter_person_detections`, `helmet_present_for_person`, `classify_person_boxes` are not used here). Write an empty file for images with no objects — a valid background negative.

## Phase C — Automated cross-check against the existing human review

Your completed 646-image person-level review is free validation data. `data/interim/label_studio/review_tasks.json` holds the completed export, and `data/processed/labels/**` holds the derived labels.

**New: `scripts/validation/crosscheck_head_labels.py`**

```
--head-labels    data/interim/head_labels
--person-labels  data/processed/labels     (recursive over train/val/test)
--images         data/raw/images
--report         data/metadata/head_label_crosscheck.json
--queue-out      data/metadata/review_queue.json
```

Per image, compare recovered head labels against reviewed person labels and bucket disagreements:

1. **Class-set mismatch** — the set of classes present differs (e.g. your review says a helmet is present, head labels show none). Highest-priority signal; 246 images have both classes present, giving good discrimination.
2. **Count shortfall** — `n_head < n_person`. Suspicious: a person you reviewed has no head box.
   *Not* an error in the reverse direction: SHWD labels every head including far-field ones the COCO person detector missed at conf 0.4, so `n_head > n_person` is expected and common.
3. **Containment failure** — a head box whose center falls in no reviewed person box, or falls outside the upper portion of the person box it sits in. `helmet_present_for_person(person_box, head_boxes, helmet_zone_fraction)` already implements exactly this geometric test and should be reused.

Emit a prioritized review queue: disagreements first, then Phase A unmatched images, then a random 10% audit sample of fully-agreeing images.

## Phase D — Manual review (the finalization gate)

**New: `docs/workflow/head_annotation_guide.md`**, covering:
- Tight head box: top of helmet/hair → chin/jawline, ear to ear; shoulders excluded.
- **Caps, beanies, hoods, bare heads → `no_helmet`.** Your current set has no class for non-hardhat headwear at all and `default_class` was `no_helmet`, so the model never got a clean lesson on it — this is the specific case that flickers.
- Back-of-head with helmet visible → `helmet`.
- Occluded heads: label if the headwear region is visible, skip if fully hidden.
- Minimum size floor (heads below it are skipped rather than labeled inconsistently).
- Explicitly supersedes the person-level rules in `dataset_plan.md` §Classes.

Workflow follows `docs/workflow/label_studio_review.md` unchanged — `labeling_config.xml` needs no edit since the two class names are the same:

1. `scripts/annotation/yolo_to_label_studio.py --images data/raw/images --labels data/interim/head_labels --document-root data/raw --class-names data/metadata/class_names.txt --output data/interim/label_studio/head_review_tasks.json`
2. Review in Label Studio, working the Phase C queue in priority order. Unmatched images arrive with no pre-annotations and are drawn from scratch.
3. Export → JSON → `scripts/annotation/label_studio_to_yolo.py --export ... --labels-output data/interim/reviewed_head_labels --class-names data/metadata/class_names.txt --require-all-reviewed`

**Manual gate D1 — this is the finalization step. Nothing downstream runs until the review is complete and `--require-all-reviewed` passes.**

## Phase E — QC, split, build v3

Reuse the existing validation scripts unchanged:

```
scripts/validation/qc_annotations.py    --labels data/interim/reviewed_head_labels --num-classes 2
scripts/validation/class_balance_audit.py --labels data/interim/reviewed_head_labels
```

**Modify: `scripts/dataset_split/split_dataset.py`** — add `--from-split-csv PATH`.

This matters for correctness of the whole exercise. A fresh stratified split would put different images in train/test than v2, confounding the head-vs-person comparison with split differences. Reusing `data/metadata/splits/image_splits.csv` (646 rows, `filename,split`) makes the A/B clean. When the flag is given, bypass `build_strata`/`stratified_split` and assign directly from the CSV; leave the existing stratified path as default so nothing else changes.

```
scripts/dataset_split/split_dataset.py \
  --images data/raw/images --labels data/interim/reviewed_head_labels \
  --output data/processed_v3 \
  --from-split-csv data/metadata/splits/image_splits.csv \
  --statistics data/metadata/statistics_v3.csv
```

Then `scripts/validation/validate_dataset.py` per split, and write `data/metadata/dataset_info_v3.json` following the v2 schema — recording head-level box definition, recovery/manual counts from Phases A and D, and the inherited split.

Note: this does **not** fix the background-negative rate (0.9% vs the 5–10% target) or the 0% mobile-domain share. Both remain open against the separate mobile-capture track.

## Phase F — Train

New `configs/training_v3.yaml` (or a `--round` variant), differing from `configs/training.yaml` in one key: **`img_size: 640` → `960`**.

Head boxes are small — projected median ≈70–80px at 640 for `no_helmet`, ~25px at p10. 960 is cheap for `yolo11n`; escalate to `yolo11s` only if small-object recall is still short.

## Verification

**1. Head-reliance acceptance gate — the primary success criterion.**

**New: `scripts/evaluation/head_reliance_test.py`** reproducing the occlusion experiment: for each correctly-detected ground-truth box, blank its top 30% and re-predict, reporting the class-unchanged / flipped / disappeared split.

- Baseline (v2 person-level, measured): **47.5% class-unchanged**
- Target (v3 head-level): **< 10% class-unchanged**

If the model still classifies with the helmet region erased, the re-annotation did not fix the shortcut and nothing else is worth measuring.

**2. Do not compare mAP across versions.** Head detection is a harder task than person detection and SHWD labels tiny far-field heads, so v3's headline mAP50 will likely look *worse* than round 1's 0.8929 while real-world behaviour improves. Record it, don't gate on it.

**3. Judge on real footage.** Run both v2 and v3 over the same held-out clip from the actual camera and compare per-frame label stability on individual people — the flicker is what this work exists to fix.

**4. Tests** (repo convention: every feature lands with tests, `uv run pytest`):
- `ml/tests/test_relabel_person_boxes.py` already has 4 VOC cases; extend for the `hat`/`person` → head-label mapping and the VOC-vs-PIL size-mismatch path.
- New unit tests for the Phase C cross-check bucketing, including the asymmetry (`n_head > n_person` is fine, `n_head < n_person` is flagged).
- New test for `--from-split-csv` asserting v3 splits match v2 exactly.
- `tests/integration/test_split_dataset.py` and `tests/integration/test_yolo_label_studio_roundtrip.py` must still pass.

## Docs to update

- `docs/workflow/dataset_plan.md` §Classes — currently mandates full-person boxes; supersede with head-level.
- `data/metadata/dataset_info.json` — add v3 alongside v2 (v2 is **not** retired the way v1 was).
- `docs/requirements/PRD.md` §161–164 and `docs/implementation-plan.md` §274 — both flag the missing SHWD annotations as an open question; Phase A closes it.
- `data/README.md` and `README.md` — new `data/processed_v3/` and head-level box definition.
