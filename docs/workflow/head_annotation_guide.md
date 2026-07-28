# Head-Level Annotation Guide — `helmet-dataset-v3`

Supersedes `docs/workflow/dataset_plan.md` §Classes for this dataset version. See
`.claude/feature-specs/head-level-reannotation.md` for the full rationale: full-person
boxes give the classifier a torso/clothing/pose shortcut instead of the head, which is
the cause of the label-flicker seen in deployment.

**Status (2026-07-25):** the planned automated recovery of SHWD's own head-level
annotations (Phase A of the feature spec) turned out to be infeasible — the upstream
GitHub repo (`njvisionpower/SafetyHelmetWearing-Dataset`) does not carry
`VOC2028/Annotations/` in its git history; the dataset is distributed only via a Baidu
Drive link. All 646 images are therefore reviewed from scratch under this guide, not
pre-annotated from a recovered source.

## Box definition

**Tight head box**: top of helmet/hair to chin/jawline, ear to ear. Shoulders excluded.
This matches SHWD's own convention, chosen so that if a source box is ever recoverable
later, it needs no geometric adjustment to match.

## Classes

| ID | Name | Rule |
|---|---|---|
| 0 | `helmet` | Hardhat/safety helmet worn on the head. Back-of-head with the helmet visible still counts. |
| 1 | `no_helmet` | Bare head, **or any non-hardhat headwear** — caps, beanies, hoods, bandanas. |

**Caps, beanies, hoods, and bare heads are all `no_helmet`.** The v2 person-level set had
no class for non-hardhat headwear at all (`default_class` was `no_helmet` with no signal
to correct it), so the model never got a clean lesson distinguishing a hardhat from a
cloth cap — this is the specific case that flickered in deployment. Do not skip cloth
headwear as "unclear"; label it `no_helmet` explicitly.

## Occlusion

- Label a head if the headwear region (top of head) is visible enough to judge
  helmet-vs-not, even if the face is occluded.
- Skip (do not box) a head that is fully hidden — e.g. entirely behind another person or
  object with no headwear visible at all.

## Minimum size

Heads below **[TODO: set a pixel floor once the first review batch shows the smallest
practically-judgeable size, e.g. ~12–15px]** are skipped rather than labeled
inconsistently. Err toward skipping over guessing — a missed small head costs recall; a
wrong-class small head costs precision on exactly the confusion this re-annotation exists
to fix.

## Workflow

Follows `docs/workflow/label_studio_review.md` unchanged (same Label Studio instance,
same local-file-serving setup) — `labeling_config.xml` needs no edit since both class
names (`helmet`, `no_helmet`) are unchanged from v2.

1. Task generation (no pre-annotations — every image is drawn from scratch, since Phase A
   recovery did not happen):
   ```bash
   uv run python -m scripts.annotation.yolo_to_label_studio \
     --images data/raw/images \
     --labels data/interim/head_labels \
     --document-root data/raw \
     --class-names data/metadata/class_names.txt \
     --output data/interim/label_studio/head_review_tasks.json
   ```
   (`data/interim/head_labels` does not need to exist — a missing label file per image is
   how "no pre-annotation, draw from scratch" is represented.)
2. New Label Studio project (e.g. `helmet-review-v3-head`), same labeling config, same
   local-files storage pointed at `data/raw`. Import `head_review_tasks.json`.
3. Review every image, all 646 — there is no priority queue (Phase C's automated
   cross-check needed recovered head labels to compare against, which don't exist here).
4. Export → JSON → convert back to YOLO:
   ```bash
   uv run python -m scripts.annotation.label_studio_to_yolo \
     --export <export.json> \
     --labels-output data/interim/reviewed_head_labels \
     --class-names data/metadata/class_names.txt \
     --require-all-reviewed
   ```

**This review pass is the finalization gate.** Nothing downstream (QC, split, training)
runs until it is complete and `--require-all-reviewed` passes.
