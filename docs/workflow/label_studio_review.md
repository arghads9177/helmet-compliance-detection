# Human Review Pass — Label Studio

Replaces CVAT (named in the spec/TDD) for the Phase 1.5 human-review step, per user
preference. Functionally equivalent for this task: review auto-generated boxes, fix
occlusions/overlaps/helmet-in-hand mislabels, export corrected YOLO labels.

**What is being reviewed (as of 2026-07-22):** the 646 validated images in
`data/raw/images/`, pre-annotated by `scripts/annotation/auto_label_persons.py`. The
**boxes** come from a COCO person detector and are usually close; the **classes** are not
information — the source dataset's own annotations were not stored, so every box was
pre-set to `no_helmet`. Setting the correct class on every box is therefore the main job
of this pass, not an occasional correction. `data/metadata/auto_label_report.json` lists
every image lacking a helmet signal (currently all of them).

One project covers the whole set — the train/val/test split is applied *after* review
(`scripts/dataset_split/split_dataset.py`), so there is nothing per-split to keep aligned
while reviewing.

## 1. Start Label Studio with local file serving enabled

Images are reviewed in place (not re-uploaded), so local-file-serving must be turned on and
pointed at `data/raw/` — the task JSON references images as
`/data/local-files/?d=images/<file>`, relative to that root.

```bash
cd /media/argha-ds/F9AD-D6C3/softmeets/cv-poc/helmet-compliance-detection
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$(pwd)/data/raw"
label-studio start
```

Opens `http://localhost:8080`. Create an account on first run (local only, no data leaves
the machine). Log in as `email2argha@gmail.com` — that account already owns the project
below.

If the server has stopped and needs restarting, use `--enable-legacy-api-token` so the
same DRF-token API calls used to set up this project keep working (the organization's
legacy-token flag was flipped on directly in `label_studio.sqlite3` for this):

```bash
setsid nohup label-studio start --enable-legacy-api-token > /tmp/label_studio.log 2>&1 &
disown
```

**Already done for the current pass (2026-07-22):** the server is running, and project
`helmet-review-v2` (id 4) was set up via the API — labeling config applied, storage
permission row added, all 646 tasks imported with their pre-annotation predictions
attached, project published. Skip straight to §3 Review. Steps 2 and the block below are
the from-scratch procedure, kept for the next dataset round.

## 2. Create the review project

1. **Create Project** → name it e.g. `helmet-review-v2`.
2. **Labeling Setup** → **Code** tab → paste the contents of
   `data/interim/label_studio/labeling_config.xml` → **Save**.
3. **Settings → Cloud Storage → Add Source Storage → Local files.** Required even though
   tasks are imported as JSON rather than synced from storage: Label Studio's
   `/data/local-files/?d=...` endpoint 404s for any path unless a `LocalFilesImportStorage`
   row exists covering it and the requesting user has permission on that project
   (`io_storages/localfiles/views.py`). Set:
   - **Absolute local path:**
     `/media/argha-ds/F9AD-D6C3/softmeets/cv-poc/helmet-compliance-detection/data/raw/images`
     — a **subdirectory** of `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT`, not the same path:
     Label Studio rejects a storage path that exactly equals the document root
     ("cannot be the same ... by security reasons").
   - **Add Storage**, then **Sync**. This registers the permission row needed for image
     serving — but if "Treat every bucket object as a source file" (`use_blob_urls`) is
     left off, Sync tries to parse every file in the folder as a JSON task list and fails
     (`.gitkeep` isn't JSON). Either turn that toggle on before syncing, or ignore the
     failed sync status — the permission row is created either way and is all this step is
     for. **If it does succeed with `use_blob_urls` on, it will auto-create one blank task
     per image with no predictions — delete all of them before importing the real task
     file in step 4**, or they'll sit alongside the real tasks with nothing pre-annotated.
4. **Import** (top of the Data Manager) → upload
   `data/interim/label_studio/review_tasks.json`. Each image appears with its
   auto-generated person boxes pre-drawn as *predictions* (the "Predictions" toggle in the
   labeling screen turns them into an editable annotation in one click).

   If images still show "There was an issue loading URL from `$image` value" after adding
   the storage, hard-refresh (Ctrl+Shift+R) — the labeling screen caches the 404 briefly.

Regenerate the task file at any time with:

```bash
uv run python -m scripts.annotation.yolo_to_label_studio \
    --images data/raw/images \
    --labels data/interim/auto_labels \
    --document-root data/raw \
    --class-names data/metadata/class_names.txt \
    --output data/interim/label_studio/review_tasks.json
```

## 3. Review

Per task:

- **Set the class on every box** — `helmet` (green) or `no_helmet` (red). Everything arrives
  as `no_helmet`, so an unchanged box is indistinguishable from an unreviewed one; treat the
  class as unset rather than as a suggestion.
- Fix box geometry: drag/resize boxes that miss the person, delete spurious ones, and **add
  people the detector missed** — small, distant, or heavily occluded people are exactly what
  a nano-sized COCO detector drops.
- Annotation policy (spec §6.4), applied uniformly: helmet in hand or under arm →
  `no_helmet`; facing away with a helmet visible on the head → `helmet`; truncated person at
  the frame edge → annotate only if head **and** torso are visible.
- An image with genuinely no people is a valid **background negative** — submit it with no
  boxes rather than skipping it. These are useful (5–10% of the set is the target), and the
  split script counts them.

Click **Submit** on each task: the export step below only picks up tasks with a submitted
annotation.

## 4. Export and convert back to YOLO

**Data Manager → Export → JSON** (not "YOLO" — the converter expects Label Studio's native
JSON so it can tell reviewed tasks from unreviewed ones). Save as
`data/interim/label_studio/review_export.json`, then:

```bash
uv run python -m scripts.annotation.label_studio_to_yolo \
    --export data/interim/label_studio/review_export.json \
    --labels-output data/interim/reviewed_labels \
    --class-names data/metadata/class_names.txt
```

Only tasks with a submitted annotation are written, so a partial review can be applied
without clobbering the rest. Once the project is finished, re-run with
`--require-all-reviewed` — it fails loudly instead of letting a stale auto-label reach
training.

## 5. QC, then split

```bash
uv run python -m scripts.validation.qc_annotations --labels data/interim/reviewed_labels --num-classes 2
uv run python -m scripts.validation.class_balance_audit --labels data/interim/reviewed_labels

uv run python -m scripts.dataset_split.split_dataset \
    --images data/raw/images \
    --labels data/interim/reviewed_labels \
    --output data/processed \
    --train 0.8 --val 0.1 --test 0.1 --seed 42
```

`split_dataset.py` refuses to run while any image lacks a label file — that guard is the
signal that the review is not finished. It writes `data/processed/` +
`dataset.yaml`, `data/metadata/splits/image_splits.csv`, and
`data/metadata/statistics.csv`.

Finally, update `data/metadata/dataset_info.json` (`review.completed: true`, real counts,
resolved `known_issues`) and `data/README.md` so the dataset version recorded there
describes what was actually built.

## Addendum — Round 2 mobile-video review (2026-07-29)

Same tool, same steps, three differences from the walkthrough above — see
`docs/workflow/dataset_plan.md` §Round 2 and
`.claude/feature-specs/phase1-round2-mobile-videos.md` for the full pipeline that
produced these tasks:

1. **Document root is `data/interim`, not `data/raw`** — the selected frames live at
   `data/interim/round2_selected_frames/`, which is *not* a subdirectory of `data/raw`.
   Set `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT` to
   `.../helmet-compliance-detection/data/interim` and point the Local Files storage's
   absolute path at `.../data/interim/round2_selected_frames` when setting up this
   project (suggested name: `helmet-review-round2-mobile`).
2. **Task file:** `data/interim/label_studio/round2_review_tasks.json` (508 tasks).
   Regenerate with the same `yolo_to_label_studio.py` invocation, substituting
   `--images data/interim/round2_selected_frames --labels data/interim/round2_auto_labels
   --document-root data/interim`.
3. **Pre-annotations already have real classes**, unlike v2's all-`no_helmet` default —
   they come from `ml/models/best.pt` (the deployed v3 head detector) at conf 0.35, so
   this pass is correction (fix wrong boxes, add the 203/508 images with zero detections)
   rather than classification from scratch. Apply `head_annotation_guide.md`'s rules
   (tight head box; caps/beanies/hoods/bare heads → `no_helmet`), not this doc's §3
   full-person policy.

After export, use `scripts/dataset_split/split_by_video.py`, **not**
`split_dataset.py` — these are video frames, and adjacent frames of one clip must stay
in one split.
