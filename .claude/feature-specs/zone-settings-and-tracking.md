# Zone Settings (Full Camera View / Polygon Zone) + Per-Person Tracking

**Status:** planned — not started.
**Scope:** `ml/` (new zone geometry + per-track compliance, tracking in `Predictor`),
`api-services/` (settings persistence, REST, pipeline integration),
`ui-services/angular/` (Zone Settings page, live-view zone awareness).
No model retraining, no new weights.
**Depends on:** Phase 4 inference pipeline (`ml/inference/predictor.py`,
`ml/postprocessing/`), Phase 5 API (`LiveState`, `EventStore`, `InferenceWorker`),
Phase 6 dashboard, `live-camera-source-control` (`CameraManager`).
**Source document:** `docs/Claude Code Prompt — Add Zone Settings with Full Camera View
and Polygon Zone.md`.

---

## 0. Repository findings that change the source document's assumptions

The source document instructs that the repository is the source of truth. Three of its
assumptions do not hold here, and the plan below is built on what the code actually does.

### 0.1 There is no person tracking today

The document's §15/§32 treat tracking and `track_id` as existing functionality to
preserve. They do not exist:

- `ml/postprocessing/compliance_state.py:4-7` — *"Presence-based, not per-person, because
  person tracking is out of scope (spec §3)"*. `ComplianceStateMachine.update()` only asks
  "is ≥1 `no_helmet` box visible in this frame".
- `docs/requirements/PRD.md:127` — "Person tracking, face recognition" listed under
  **Out of scope (v1 / this POC)**.
- `docs/architecture/TDD.md:239` — presence-based duplicate suppression is a *documented,
  accepted* trade-off: two simultaneous violators produce one event.

**Decision (confirmed with the project owner): tracking is in scope for this feature.**
Ultralytics ByteTrack is added to `Predictor`, and a new per-track compliance monitor
replaces the presence-based machine at runtime. The existing `ComplianceStateMachine` is
kept intact and reachable via `tracking.enabled: false` so the pre-tracking pipeline
remains available for regression comparison and rollback.

This is a larger change than the zone feature itself, so it is sequenced as its own
phases (3–4) that land and are tested *before* zone filtering is wired in (phase 5).

### 0.2 The model detects heads, not people

The promoted model (v3 head-level re-annotation, v4) emits two classes only —
`data/metadata/class_names.txt` is `helmet` / `no_helmet`. There is no `person` class.
`configs/inference.yaml:16-27` documents the v2→v3 switch from full-person boxes to
head-sized boxes, which is why `img_size` went back to 640.

`LiveState.person_count` is therefore literally `len(detections)` — a count of *head*
detections (`inference_worker.py:47`).

**Consequence for §14 of the document:** "bottom-center of the person bounding box ≈ the
feet/ground contact point" cannot be used. The bottom-center of a head box is the chin,
which sits well above the floor in image space. A polygon drawn around a floor area would
contain almost no head boxes and the zone would silently match nothing.

**Decision:** the polygon is an **image-space region of interest**, not a ground plane,
and the representative point is the **head box centroid**. The Zone Settings UI states
this explicitly ("Draw the zone around the area where workers' heads appear, not the
floor") so the operator draws the correct region. This is recorded as a design constraint
in §3.4 below.

### 0.3 There is no mutable-settings persistence mechanism yet

- `configs/*.yaml` are committed, hand-written with extensive comments, and loaded through
  an `@lru_cache`'d reader (`scripts/utilities/config.py:19`). They are not writable at
  runtime — a programmatic write would destroy the comments and the cache would not see it.
- `api-services/config/.env` is deploy configuration read once by pydantic-settings.
- `outputs/events.db` (SQLite, `EventStore`) is the only writable persistent store, and its
  schema is events-only.

**Decision:** a dedicated JSON file at `outputs/zone_settings.json` (path configured in
`configs/api.yaml`). Rationale in §3.2. `outputs/` is already the writable runtime
directory (`.gitignore:189`) alongside `events.db`, snapshots and logs, so the file
survives every restart the document lists and needs no new dependency, no new database,
and no change to the events schema.

---

## A. Current architecture (as built)

```
CAMERA_URL (.env)  or  POST /api/camera/connect
        │
        ▼
CameraManager (api-services/app/services/camera_manager.py)
  · owns Predictor for process lifetime (weights loaded once)
  · rebuilds ComplianceStateMachine + InferenceWorker per connect()
  · one threading.Lock serializes all mutation
        │
        ▼
InferenceWorker._run()  — one daemon thread, sole owner of camera + model
  cv2.VideoCapture(url), CAP_PROP_BUFFERSIZE=1 (drop stale frames)
        │
        ▼
process_frame()  (inference_worker.py:28-78)
  1. detections = predictor.predict(frame)          → list[Detection]
  2. annotated  = draw_detections(frame, detections)
  3. counts     = len / helmet / no_helmet
  4. event      = state_machine.update(detections, ts)   ← presence-based
  5. live_state.update_frame(...)
  6. if event:  render_evidence + save_evidence + event_store.add_event
                + live_state.record_violation
        │
        ├──► LiveState (lock-guarded, in-memory)  ──► GET /api/status (1 Hz poll)
        │                                          └► GET /api/stream (MJPEG)
        └──► EventStore (outputs/events.db)        ──► GET /api/events[/{id}[/snapshot]]
                                                          │
                                                          ▼
                                             Angular dashboard (routes: /live, /events)
                                               live-monitoring → video-panel → <img src=/api/stream>
                                                                             detection-overlay
                                                                             camera-settings
```

Key properties the plan must not break:

| Property | Where | Why it matters |
|---|---|---|
| The worker thread is the **only** thing touching camera/model | `inference_worker.py`, `camera_manager.py:1-10` | Any zone/tracker reset must execute *on that thread*, not from an HTTP handler |
| All `CameraManager` mutation is under one lock | `camera_manager.py:51` | New zone-apply path must use the same lock |
| Routes read `LiveState`/`EventStore` only | `routes/status.py`, `routes/events.py` | Zone state must be exposed through the same read path, not a side channel |
| The stream is **server-annotated JPEG** | `routes/stream.py` | The polygon can be burned into the frame server-side; no client-side polygon rendering needed on `/live` |
| `Detection` is a frozen-ish dataclass used by 5+ modules | `ml/inference/predictor.py:16-25` | `track_id` must be added as a *defaulted* field |

---

## B. Design decisions

### B.1 Zone settings data model

Stored file — `outputs/zone_settings.json`:

```json
{
  "version": 1,
  "mode": "polygon",
  "polygon": {
    "name": "Helmet Safety Zone",
    "points": [[0.0625, 0.1667], [0.4688, 0.1481], [0.5469, 0.6019], [0.0521, 0.6296]]
  },
  "updated_at": "2026-08-12T17:30:20"
}
```

Fresh installation (file absent), and the fallback for any corrupt/invalid file:

```json
{ "version": 1, "mode": "full_camera", "polygon": null, "updated_at": null }
```

- `mode` ∈ `{"full_camera", "polygon"}`. **`full_camera` is the default.**
- `polygon` is retained when the mode is switched back to `full_camera` (document §6/§12)
  — only `mode` decides what is active.
- `version` is an explicit schema version so a future field addition has a migration hook.

### B.2 Persistence: JSON file, not YAML and not SQLite

| Option | Verdict |
|---|---|
| `configs/zone.yaml` | **No.** `configs/` is committed, comment-heavy, and read through an `lru_cache` — a runtime writer would clobber comments and the cached read would go stale. |
| New table in `outputs/events.db` | **No.** Couples operator settings to the event log; `api-services/tests/conftest.py:26` swaps in a throwaway `EventStore` per test, which would silently take zone settings with it. Document §30 also says not to modify the events schema unnecessarily. |
| **`outputs/zone_settings.json`** | **Yes.** Same writable runtime dir as `events.db`/snapshots/logs, already gitignored, maps 1:1 to the API payload, no new dependency. |

Write is atomic: serialise → write `outputs/zone_settings.json.tmp` → `os.replace()`. That
makes a torn file impossible even if the process dies mid-save, so "corrupt config" is a
theoretical path we still handle rather than a routine one.

Path configured as `zone_settings_path: outputs/zone_settings.json` in `configs/api.yaml`,
alongside the existing `event_db_path` / `snapshot_dir`.

### B.3 Coordinates: normalized [0, 1], resolved to pixels per frame

Document §8 requires an explicit transformation. Four resolutions are in play: the camera's
native frame, the letterboxed 640×640 model input (internal to Ultralytics — detections come
back already mapped to frame pixels, `predictor.py:83`), the `<img>` element box, and the
letterboxed content box inside it (`object-contain`).

**Stored form: normalized floats in [0, 1], relative to the camera frame.** Chosen over raw
pixels because the operator can swap the camera source at runtime
(`POST /api/camera/connect`) and a 1920×1080 polygon would be meaningless against a
1280×720 replacement. Normalization also makes "points inside the frame" a trivial bounds
check.

Browser click → stored point, exactly:

1. The `<svg>` overlay carries `viewBox="0 0 {frame_width} {frame_height}"` and
   `preserveAspectRatio="xMidYMid meet"`, and sits in the same box as the
   `object-contain` `<img>`. Both therefore letterbox identically — the SVG user-space
   coordinate system *is* camera-frame pixel space, with no manual letterbox arithmetic.
2. On click: `pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;`
   `const p = pt.matrixTransform(svg.getScreenCTM().inverse())` → exact frame pixels,
   correct under any CSS scaling, zoom, or device pixel ratio.
3. Store `[p.x / frame_width, p.y / frame_height]`, rounded to 4 decimals.

Rendering back is the inverse; because the SVG user space is already frame pixels, the saved
polygon renders by multiplying by `frame_width`/`frame_height` only.

`frame_width` / `frame_height` come from a new pair of `LiveState` fields set by the worker
from `frame.shape` — see phase 5. If the camera has never connected they are `0`, and the
editor shows "Connect a camera to draw a zone" instead of an unusable canvas.

Backend never trusts the client: `ZoneFilter` recomputes pixel coordinates from the
normalized points against **the current frame's** shape on every frame, so a mid-run
resolution change degrades gracefully instead of misaligning.

### B.4 Zone membership: head-box centroid + margin + per-track hysteresis

Per §0.2, the representative point is the **centroid** of the head box,
`((x1+x2)/2, (y1+y2)/2)`, not §14's bottom-center.

Membership test: `cv2.pointPolygonTest(polygon_px, point, measureDist=True) >= -margin_px`,
with `margin_px` from config (default 12). The signed distance gives a small tolerance band
in one call, no extra geometry code.

Document §16's boundary-flicker requirement is solved properly now that tracks exist —
per-track consecutive confirmation (hysteresis):

```
track outside, N=enter_frames consecutive frames measured inside  → becomes INSIDE
track inside,  M=exit_frames  consecutive frames measured outside → becomes OUTSIDE
```

with `enter_frames: 3`, `exit_frames: 5` (asymmetric on purpose: slow to drop a person who
is genuinely in the zone, so a brief occlusion or a jittery box does not silently stop
monitoring them). A track with no state yet is seeded on its first frame by the raw test,
so entry is not delayed for someone who walks straight in.

### B.5 Tracking: Ultralytics ByteTrack

Verified directly against the pinned version (`uv.lock` → `ultralytics==8.4.102`):

| Question | Verified answer | Evidence |
|---|---|---|
| Does it work with the OpenVINO IR backend? | **Yes.** The ByteTrack path is pure NumPy over `result.boxes`; only `botsort`/`tracktrack`/`deepocsort` with ReID reach into `predictor.model.model` as a `torch.nn.Module`. | `ultralytics/trackers/track.py::on_predict_start` |
| Does a track survive its class flipping `helmet` → `no_helmet`? | **Yes — this is the whole feature.** Association cost is IoU-only (`iou_distance` + optional `fuse_score`), with no class gating, and `STrack.update()` overwrites `self.cls` from the matched detection each frame. So `track_id` is stable across a helmet removal. | `byte_tracker.py::get_dists`, `STrack.update` (`self.cls = new_track.cls`) |
| Can tracker state be reset on zone change? | **Yes.** `BYTETracker.reset()` clears tracked/lost/removed, reinitialises the Kalman filter, and calls `reset_id()`. Note it resets the **global** `STrack` ID counter, so IDs restart at 1 after a reset — intended here ("begin fresh tracking under new zone", §27/§28). | `byte_tracker.py::reset` |

`bytetrack.yaml` over `botsort.yaml`: no ReID network and no global motion compensation, so
it adds Kalman + Hungarian only — negligible against the ~170–200 ms OpenVINO forward pass
this CPU-only box runs at (`configs/inference.yaml:4-8`).

**Two behaviours that must be stated up front, because they change output even in
`full_camera` mode:**

1. `model.track()` drops detections that did not become confirmed tracks, and a brand-new
   track is not emitted on its very first frame (`STrack.activate` only sets
   `is_activated=True` when `frame_id == 1`). A newly appearing head therefore surfaces one
   frame later than it does today. This *helps* suppress single-frame false positives, but
   it is a real change to per-frame counts.
2. `conf_threshold: 0.5` (deliberately raised, with a long rationale at
   `configs/inference.yaml:28-40`) sits above ByteTrack's `track_high_thresh: 0.25` and
   `track_low_thresh: 0.1`, so every detection lands in the high bucket and the
   second-stage low-score recovery is inert. ByteTrack effectively runs as a Kalman+IoU
   tracker with a 30-frame lost-track buffer. **Do not lower `conf_threshold` to "fix"
   this** — it is tuned against the deployed-accuracy target
   (`docs/reports/accuracy_validation_v3.md`); any change requires re-running
   `scripts/evaluation/validate_deployed_accuracy.py`. Logged as a future tuning option, not
   part of this feature.

Because of (1), `tracking.enabled` is a config flag. `false` keeps `predictor.predict()` and
`ComplianceStateMachine` exactly as they are today — the honest regression baseline and the
rollback switch.

### B.6 Per-track compliance

New `TrackComplianceMonitor` (`ml/postprocessing/track_compliance.py`), one small state
machine per `track_id`:

```
COMPLIANT ──(violation_confirm_frames consecutive no_helmet)──► VIOLATION_ACTIVE → emit Event
VIOLATION_ACTIVE ──(violation_clear_frames consecutive helmet/absent)──► COMPLIANT
per-track cooldown: min seconds between two events for the SAME track_id
eviction: per-track state dropped track_ttl_frames after the track was last seen
```

Consequences, all of them intended:

- Two simultaneous violators now produce **two** events — this closes the
  `TDD.md:239` trade-off, so that risk row must be updated (phase 9).
- `violation_confirm_frames` (3) is the document §15 example (`helmet ×3 → no_helmet ×3 →
  confirmed`) and is a genuinely new guard: the current machine fires on the *first*
  `no_helmet` frame.
- The aggregate `LiveState.compliance_state` stays a single string —
  `VIOLATION_ACTIVE` if any track is in violation, else `NO_VIOLATION` — so
  `StatusResponse`, the dashboard chips, and the pulse-glow animation keep working
  unchanged.

`ml/postprocessing/compliance_state.py` is **not modified**. Its tests
(`ml/tests/test_compliance_state.py`) keep passing untouched.

### B.7 Runtime zone/tracker reset without a thread race

`CameraManager` runs on the HTTP thread; the tracker and compliance state live on the worker
thread. Resetting them from the HTTP handler would mutate tracker internals mid-inference.

`ZoneRuntime` (new, lock-guarded) is created once by `CameraManager` and handed to the
worker:

```
PUT /api/settings/zone  (HTTP thread)
   store.save(settings)                      # atomic file write
   zone_runtime.apply(settings)              # swap ZoneFilter, raise reset flag  [under lock]
   ── returns 200 immediately ──

worker thread, top of each frame:
   if zone_runtime.take_reset():             # test-and-clear, under lock
       predictor.reset_tracker()
       compliance.reset()
   zone_filter = zone_runtime.current()      # snapshot under lock
```

The reset therefore always executes on the thread that owns the model. This satisfies
document §27/§28 (no stale track state across a zone change) without stopping the camera or
reloading weights.

`ZoneRuntime` is also the single place `mode`/`polygon` is read for the status payload, so
UI and pipeline can never disagree about what is active.

---

## C. Phase plan

Every phase ends with the application running and `uv run pytest` green. Phases 1–4 add
code that nothing calls yet, so nothing can regress until phase 5 wires it in.

---

### Phase 0 — Branch, spec, config keys

**Goal:** a working branch and the config surface, with zero behaviour change.

| Item | Detail |
|---|---|
| Branch | `feature/helmet-zone-settings` off `main`. The untracked source document in `docs/` is left alone; no stash, no reset. |
| `.claude/feature-specs/zone-settings-and-tracking.md` | This document. |
| `configs/api.yaml` | `zone_settings_path: outputs/zone_settings.json` |
| `configs/inference.yaml` | New `zone:` block (`boundary_margin_px: 12`, `enter_frames: 3`, `exit_frames: 5`) and `tracking:` block (`enabled: false` for now, `tracker: bytetrack.yaml`, `violation_confirm_frames: 3`, `violation_clear_frames: 15`, `track_ttl_frames: 60`, `per_track_cooldown_seconds: 7`), each key commented in the file's established style. |

`tracking.enabled` starts `false` and is flipped to `true` in phase 5, so phases 3–4 can land
without changing runtime behaviour.

**Gate:** `uv run pytest` green, app starts, `/live` unchanged.

---

### Phase 1 — Zone geometry library

**New — `ml/postprocessing/zone.py`** (pure geometry, no I/O, no OpenCV window deps):

- `ZoneMode` enum (`FULL_CAMERA`, `POLYGON`).
- `Polygon` dataclass — `name: str`, `points: list[tuple[float, float]]` (normalized).
- `validate_polygon(points) -> list[str]` returning human-readable errors (document §9):
  - `< 3` points → *"Please select at least 3 points to create a valid polygon."*
  - any coordinate outside `[0, 1]` → *"Polygon points must be inside the camera frame."*
  - consecutive duplicates (within 1e-4) → *"Remove duplicate consecutive points."*
  - self-intersecting (pairwise non-adjacent segment intersection; ≤ ~12 points, so the
    O(n²) check is free) → *"Invalid polygon. Please select a non-self-intersecting zone."*
  - shoelace area `< 0.005` of the frame → *"The selected zone is too small."*
- `ZoneFilter`:
  - `ZoneFilter.full_camera()` — `split()` returns `(all_detections, [])`, no geometry
    evaluated at all. This is the backward-compatibility guarantee in code, not in comments.
  - `ZoneFilter.from_polygon(polygon, margin_px, enter_frames, exit_frames)`
  - `split(detections, frame_shape) -> tuple[active, inactive]` — centroid + margin +
    per-track hysteresis (§B.4); `forget(track_ids)` prunes hysteresis state for tracks the
    tracker has dropped.
  - `pixel_points(frame_shape) -> np.ndarray` for drawing.

**New — `ml/tests/test_zone.py`:** every validation rule above (accept/reject),
inside/outside/on-boundary membership, margin behaviour, hysteresis (a detection alternating
in/out across frames must not flip state), `full_camera()` returning input unchanged and
untouched, normalized→pixel mapping at two different frame sizes.

**Gate:** new tests green; nothing else imports the module yet.

---

### Phase 2 — Persistence + REST API

| File | Current responsibility | Required change | Reason |
|---|---|---|---|
| `api-services/app/services/zone_settings_store.py` | *new* | `ZoneSettingsStore(path)` — `load()` (missing/corrupt/invalid → `full_camera` default + `logger.error` + a `last_error` string), `save(settings)` (validate → atomic tmp+`os.replace`) | Document §19 Option A/C, §26 fail-safe |
| `api-services/app/schemas/zone.py` | *new* | `PolygonSchema`, `ZoneSettingsRequest`, `ZoneSettingsResponse` | Matches the existing one-module-per-resource schema layout |
| `api-services/app/routes/settings.py` | *new* | `GET /api/settings/zone`, `PUT /api/settings/zone` | Document §18. `/api/settings/…` is a new namespace; no existing endpoint can absorb it cleanly |
| `api-services/main.py` | Builds app state in `lifespan` | Build `ZoneSettingsStore` + `ZoneRuntime` into `app.state`, load settings at startup, `include_router(settings.router)` | Document §26 startup load |

**`GET /api/settings/zone`** →

```json
{
  "mode": "polygon",
  "polygon": { "name": "Helmet Safety Zone", "points": [[0.06,0.17],[0.47,0.15],[0.55,0.60],[0.05,0.63]] },
  "updated_at": "2026-08-12T17:30:20",
  "frame_width": 1920,
  "frame_height": 1080,
  "config_error": null
}
```

`frame_width`/`frame_height` are read from `LiveState` so the editor gets its coordinate
space from the same 1 request; `config_error` is non-null when the saved file failed to load
and the backend fell back to `full_camera` (document §26 "make the error visible to the
operator").

**`PUT /api/settings/zone`** — body `{"mode": "polygon", "polygon": {...}}` or
`{"mode": "full_camera"}`.

- `422` with `{"detail": "<validation message>"}` from `validate_polygon` — the same
  function the UI uses, so messages never diverge.
- `422` if `mode == "polygon"` with no polygon and none stored.
- `200` returns the saved settings. `mode: "full_camera"` **preserves** any stored polygon
  (§6/§12).
- Applies to `ZoneRuntime` after a successful save, so the change takes effect on the next
  frame with no restart.

**New — `api-services/tests/test_zone_settings.py`:** default when the file is absent;
round-trip save→load; corrupt JSON → `full_camera` + `config_error` populated and no
exception; polygon retained across a switch to `full_camera` and back; each validation
rejection; persistence across a fresh `TestClient` (restart proxy).

**Gate:** new + existing API tests green. The pipeline still ignores zone settings entirely.

---

### Phase 3 — ByteTrack in the predictor

| File | Current responsibility | Required change | Reason |
|---|---|---|---|
| `ml/inference/predictor.py` | Loads YOLO/OpenVINO, `predict()` → `list[Detection]` | Add `track_id: int | None = None` to `Detection` (**defaulted** — every existing construction site keeps compiling); add `track(frame)` using `model.track(persist=True, tracker=...)`; add `reset_tracker()` walking `model.predictor.trackers` and calling `.reset()` (no-op when the predictor has not been built yet); read `tracking.*` in `from_config` | §B.5 |

`predict()` is **not** modified — `track()` is a sibling method. Existing callers
(`ml/inference/image.py`, `video.py`, `scripts/inference/run_inference.py`,
`tests/integration/test_inference_pipeline.py`) are untouched.

`result.boxes.id` is `None` when no track is confirmed on a frame; `track()` must handle
that and return `[]` rather than raising.

**New — `ml/tests/test_predictor_tracking.py`:** with a fake ultralytics model (the pattern
already used in `api-services/tests/test_camera.py`) — `track_id` populated on results;
`boxes.id is None` → empty list, no exception; `reset_tracker()` safe before the first
inference; `predict()` output byte-identical to today's.

**Gate:** all tests green. `tracking.enabled` is still `false`, so runtime is unchanged.

---

### Phase 4 — Per-track compliance monitor

**New — `ml/postprocessing/track_compliance.py`** implementing §B.6:

- `TrackComplianceMonitor(violation_confirm_frames, violation_clear_frames, per_track_cooldown_seconds, track_ttl_frames)`
- `update(detections, timestamp) -> list[Event]` — zero, one, or several events per frame
- `aggregate_state() -> str` — `"VIOLATION_ACTIVE"` / `"NO_VIOLATION"` for `LiveState`
- `reset()` — clears all per-track state (called on zone change)
- `active_track_ids()` — lets `ZoneFilter.forget()` prune hysteresis for dead tracks

`Event` gains `track_id: int`. `ml/postprocessing/compliance_state.py` is untouched.

**New — `ml/tests/test_track_compliance.py`:** the document §29 "Helmet Compliance" and
"Tracking" matrices, driven by synthetic `Detection` sequences — helmet only → no event;
`no_helmet` for `confirm-1` frames → no event; the `confirm`-th frame → exactly one event;
a single misclassified frame mid-compliance → no event; helmet removal on a stable
`track_id` → event; no duplicate while the violation stays active; recovery after
`clear_frames` then a fresh violation → a second event; two tracks violating together →
**two** events with distinct `track_id`s; per-track cooldown suppression; state evicted
after `track_ttl_frames`.

**Gate:** all tests green; still not wired into the worker.

---

### Phase 5 — Runtime integration

The only phase that changes live behaviour. `tracking.enabled` flips to `true` here.

| File | Current responsibility | Required change | Reason |
|---|---|---|---|
| `api-services/app/services/zone_runtime.py` | *new* | Lock-guarded holder: `current()`, `apply(settings)`, `take_reset()`, `describe()` (mode + zone name for status) | §B.7 — race-free reset on the worker thread |
| `api-services/app/services/inference_worker.py` | `process_frame` runs predict → draw → state machine → evidence/event | Accept `zone_runtime` + a compliance object; at frame top `take_reset()` → `predictor.reset_tracker()` + `compliance.reset()`; `raw = predictor.track(...)` when tracking is on else `predictor.predict(...)`; `active, inactive = zone_filter.split(raw, frame.shape)`; counts and compliance fed **`active` only**; loop over the returned event list | The single place where zone filtering belongs — after detection/tracking, before the compliance decision (document §13) |
| `api-services/app/services/camera_manager.py` | Owns `Predictor`, rebuilds state machine + worker per `connect()` | Build `TrackComplianceMonitor` (or the legacy machine when tracking is off); hold `ZoneRuntime`; call `predictor.reset_tracker()` inside `_stop_worker_locked` so a reconnect never inherits tracks from the previous camera | Same lock discipline as today |
| `api-services/app/services/live_state.py` | Shared lock-guarded snapshot | Add `frame_width`, `frame_height`, `zone_mode`, `zone_name`, `persons_outside_zone`; set width/height from `frame.shape` in `update_frame` | Editor coordinate space (§B.3) + document §22 live-view zone indicator, delivered through the existing 1 Hz poll rather than a second polling loop |
| `api-services/app/schemas/status.py` | `StatusResponse` | Same five fields | Keeps one status contract |
| `api-services/app/services/event_store.py` | SQLite events table | Idempotent migration adding nullable `track_id INTEGER`, `zone_mode TEXT`, `zone_name TEXT` (`PRAGMA table_info` → conditional `ALTER TABLE ADD COLUMN`); `add_event` accepts them; new `set_snapshot(event_id, path)` | Document §24 zone-tagged events, §30 preserve existing rows — old rows read back with `NULL`, no rewrite |
| `api-services/app/schemas/events.py` | `EventResponse` | `trackId: int | None`, `zoneMode: str | None`, `zoneName: str | None` (nullable → historical events still validate) | |

**Evidence filename fix (small, included here because this phase makes it acute).**
Today `save_evidence` names files from `ComplianceStateMachine._event_count`
(`inference_worker.py:64`), which restarts at 1 on every `connect()` — so reconnecting the
camera silently overwrites `event_0001_annotated.jpg`. This is a pre-existing bug, and
per-track events make collisions far more likely. Fix: insert the event first to obtain the
unique `EVTnnnn` id, save evidence as `{EVT0001}_annotated.jpg` / `_original.jpg`, then
`event_store.set_snapshot(...)`. `GET /api/events/{id}/snapshot` needs no change.

**Full Camera View backward compatibility** (document §17) — verified by construction:
`ZoneFilter.full_camera().split()` returns `(detections, [])` without evaluating any
geometry, so in `full_camera` mode the only difference from today's pipeline is the
tracking upgrade from phase 3–4, which is itself gated by `tracking.enabled`. Setting
`tracking.enabled: false` reproduces the current pipeline exactly.

**Gate:** `uv run pytest` green including `tests/integration/test_api_pipeline.py` and
`tests/end_to_end/`; manual run against a live camera in both modes.

---

### Phase 6 — Visualization & evidence

| File | Current responsibility | Required change | Reason |
|---|---|---|---|
| `ml/postprocessing/evidence.py` | `draw_detections`, `draw_timestamp`, `render_evidence`, `save_evidence` | `draw_detections(frame, detections, inactive=(), polygon_px=None)`; draw the polygon as a translucent filled outline; render `inactive` detections in muted grey with a dashed edge and no confidence label; append `#<track_id>` to the label when present | Document §22/§23/§25 — because the stream is server-annotated, one change serves the live view *and* the evidence snapshot |
| `ml/tests/test_evidence.py` | Existing drawing tests | Extend: existing signature still works (defaults), polygon drawn when supplied, muted boxes distinguishable, track id in the label | |

Both the MJPEG stream and the saved snapshot then show: full frame, active polygon,
violating box, track id, class, timestamp — document §25 in full, with no client-side
polygon rendering on `/live`.

**Gate:** tests green; visual check of `/api/stream` and a saved snapshot in both modes.

---

### Phase 7 — Angular Zone Settings page

| File | Change |
|---|---|
| `src/app/core/models/zone.model.ts` | *new* — `ZoneMode`, `PolygonZone`, `ZoneSettings` |
| `src/app/core/services/api.service.ts` | `getZoneSettings()`, `saveZoneSettings(settings)` — same thin-wrapper style as `connectCamera()` |
| `src/app/core/models/status.model.ts` | `frame_width`, `frame_height`, `zone_mode`, `zone_name`, `persons_outside_zone` |
| `src/app/app.routes.ts` | `{ path: 'settings/zone', loadComponent: … }` — lazy, matching `/live` and `/events` |
| `src/app/shared/nav/nav.html` | Third nav link "Zone Settings" with a matching 24×24 stroke-1.75 inline SVG, same classes as the existing two |
| `src/app/features/zone-settings/zone-settings.{ts,html,spec.ts}` | *new* — page shell: header, mode radio group, live status, Clear / Save actions |
| `src/app/features/zone-settings/components/polygon-editor/{ts,html,spec.ts}` | *new* — `<img src=/api/stream>` + absolutely positioned `<svg>` overlay |

**Polygon editor mechanics** (§B.3): `<svg viewBox="0 0 frame_width frame_height"
preserveAspectRatio="xMidYMid meet">` layered over the `object-contain` `<img>`; click →
`getScreenCTM().inverse()` → frame pixels → normalized. Point handles are `<circle>` with
`vector-effect="non-scaling-stroke"` so they stay crisp at any display size; drag-to-move a
handle via pointer events; the in-progress edge follows the cursor; clicking the first
handle closes the polygon. **No new frontend library** (document §31) — plain SVG and
Angular signals.

**UI state** (`signal`-based, `ChangeDetectionStrategy.OnPush`, matching the existing
components):

```
mode        : signal<ZoneMode>            loaded from GET, default 'full_camera'
draftPoints : signal<[number,number][]>   seeded from the saved polygon on entering polygon mode
saved       : signal<ZoneSettings|null>
dirty       : computed  → draft differs from saved
errors      : signal<string[]>            client-side validate_polygon mirror + server 422
```

Behaviour per document §10–§12: selecting **Full Camera View** disables the editor and
shows the preview with an "entire frame is active" note, without clearing `draftPoints`;
selecting **Polygon Zone Selection** loads the saved polygon for editing; **Clear** resets
the draft only (never the server); **Save** PUTs and refreshes from the response.

**Styling** (§20/§21): existing Tailwind tokens only (`surface-0..3`, `line`,
`line-strong`, `text`/`text-dim`, `brand-*`, `ok/warn/danger-*` from
`src/tailwind.css`), reusing `app-card` and `app-badge`. Status block renders
`Active Mode: Polygon Zone` / `Zone Status: Saved`, or `Active Mode: Full Camera View`.

**Specs:** `zone-settings.spec.ts` (loads settings, mode switch preserves the draft, Save
posts the right body, server 422 surfaces the message) and `polygon-editor.spec.ts`
(click→normalized conversion against a stubbed `getScreenCTM`, min-3-point rule, clear,
close-polygon). `api.service.spec.ts` extended, following the existing spec conventions.

**Gate:** `npm test` green; page usable end-to-end against the real API.

---

### Phase 8 — Live Monitoring zone awareness

| File | Change |
|---|---|
| `features/live-monitoring/components/video-panel/video-panel.html` | "Detection Area: Full Camera View" / "Detection Area: {{ zone_name }}" chip in the header strip, next to the existing camera/FPS chips |
| `features/live-monitoring/components/detection-overlay/{ts,html}` | New "Outside zone" row (from `persons_outside_zone`), shown only in polygon mode, so it is obvious that off-zone people are seen but not judged (§23) |
| `features/live-monitoring/live-monitoring.html` | Pass the new status fields through |

The polygon itself is already burned into the stream by phase 6 — no client-side geometry
on this page.

**Gate:** existing live-monitoring specs updated and green.

---

### Phase 9 — Regression, performance, docs

**Regression (document §17, §29 "Mode Compatibility"):**

- `tests/integration/test_zone_pipeline.py` *(new)* — drives `process_frame` over a
  synthetic sequence with stubbed detections: person inside → event; person outside → no
  event, no snapshot, no DB row; person crossing the boundary → stable, no flapping; a zone
  change mid-sequence → tracker + compliance reset and no stale-state event.
- `tests/integration/test_inference_pipeline.py` — extended with a `full_camera` +
  `tracking.enabled: false` run asserting output identical to the pre-feature baseline.
- `tests/end_to_end/test_functional.py` — extended: save a zone, restart the app object,
  assert the zone is still active (document §29 "Polygon persists after restart").
- `tests/performance/test_latency.py` — re-run to confirm tracking has not pushed per-frame
  latency past the Phase 7 budget; record in `docs/reports/performance_v4.md`.

**Docs (required by `CLAUDE.md`):**

- `docs/requirements/PRD.md:127` — remove "Person tracking" from Out of scope; add the zone
  modes as functional requirements.
- `docs/requirements/PRD.md:44` — the solution-mapping row still says "(no tracking)".
- `docs/architecture/TDD.md:239` — the risk row "Presence-based duplicate suppression (no
  tracking) undercounts simultaneous violators as one event" is **resolved** by phase 4;
  replace it with the new risks (ID switches under occlusion; first-frame track confirmation
  delay).
- `docs/architecture/TDD.md` §6 (module design), §7 (configuration), §8 (API) — add
  `zone.py` / `track_compliance.py`, the new config blocks, and `/api/settings/zone`.
- `README.md` — Zone Settings in the feature list and the dashboard walkthrough.
- `docs/implementation-plan.md` — a Phase 9 entry summarising this slice, matching the
  existing phase-log style.

**Dependency export:** no new Python dependency is introduced (ByteTrack ships inside
`ultralytics`, `cv2` and `numpy` are already direct deps), so `uv export` is not required.
If that changes, run `uv export --no-dev -o requirements.txt` plus the scoped
`api-services/requirements.txt` re-export, per `CLAUDE.md`.

**Gate:** full `uv run pytest` + `npm test` green; manual acceptance pass over §35.

---

## D. Migration plan

| Concern | Handling |
|---|---|
| Existing installs with no `outputs/zone_settings.json` | `load()` returns the `full_camera` default. Nothing to migrate; the file is created on first save. Fresh install = current behaviour, as document §35 requires. |
| Existing rows in `outputs/events.db` | `PRAGMA table_info(events)` → `ALTER TABLE events ADD COLUMN` only for missing columns, run at `EventStore.__init__` next to the existing `CREATE TABLE IF NOT EXISTS`. Idempotent; existing rows keep every value and read back with `NULL` in the three new columns. No table rebuild, no data rewrite. |
| Existing evidence JPEGs | Untouched. The new `EVTnnnn`-based naming applies only to events created after the upgrade; old rows keep their stored `snapshot` paths, and `GET /api/events/{id}/snapshot` reads the stored path either way. |
| Rollback | `tracking.enabled: false` restores today's inference pipeline; deleting `outputs/zone_settings.json` restores full-camera detection. Neither requires a code change. |

## E. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Head-box centroid confuses operators who expect a floor zone | Medium | Wrong zone drawn → silently no detections | Explicit UI copy; the live view burns in the polygon so a mismatch is visible immediately |
| ByteTrack ID switches when two heads overlap | Medium | A violation restarts under a new `track_id`; at worst one duplicate event | Per-track cooldown limits the damage; accepted for a POC |
| One-frame confirmation delay changes per-frame counts | Certain (by design) | Low | Documented in §B.5; `tracking.enabled: false` is the exact-baseline switch |
| ByteTrack's low-score recovery inert at `conf_threshold: 0.5` | Certain | Low | Documented; lowering conf requires re-running deployed-accuracy validation and is out of scope |
| Tracking adds per-frame latency on a CPU-only box | Low | Kalman+IoU only, vs ~170–200 ms inference | Phase 9 re-runs `tests/performance/test_latency.py` |

## F. Explicitly out of scope

Per document §31: multi-zone, multi-camera, per-user zones, cloud config storage, GIS,
ReID-based tracking (`botsort`/`deepocsort`), retraining or replacing the model, changing
`conf_threshold`, and any new frontend dependency.
