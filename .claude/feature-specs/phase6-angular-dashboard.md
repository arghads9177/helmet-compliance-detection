# Phase 6 — Angular Dashboard

**Spec sections used:** spec §9 UI, §17 enhancements.
**Depends on:** Phase 5 (`api-services` — `/api/status`, `/api/events`, `/api/events/{id}`,
`/api/events/{id}/snapshot`, `/api/health`, `/api/stream`), all built against the promoted
Round 1 (provisional) model.

## Scope

1. **Scaffold** `ui-services/angular/` as an Angular 20 standalone-component app (per the
   TDD's Phase-0 deviation from the skill's Streamlit default), routing enabled, SCSS.
2. **`src/app/core/services/api.service.ts`** — thin wrapper around `HttpClient` for every
   Phase 5 endpoint: `getStatus()`, `getEvents(limit, offset)`, `getEvent(id)`,
   `snapshotUrl(id)`, `streamUrl()`. The API base URL comes from `src/environments/` and is
   the Angular-idiomatic mirror of `ui-services/config/.env`'s `API_BASE_URL` (Angular
   environment files are resolved at build time, not runtime `.env` reads — documented
   deviation, values kept in sync by hand for this POC).
3. **Page 1 — Live Monitoring** (`features/live-monitoring/`):
   - `<img>` bound to `GET /api/stream` (server-side annotated MJPEG feed — boxes/labels
     are already burned in, no client-side detection).
   - Stats panel polled from `GET /api/status` every second: person/helmet/no_helmet
     counts, total violations, last violation time, live FPS (§17 #2), camera connection
     status (§17 #3).
   - Latest-alert banner: `⚠ Helmet Violation Detected` + timestamp, shown when
     `compliance_state === 'VIOLATION_ACTIVE'` and driven by `last_violation_time`.
4. **Page 2 — Event Log** (`features/event-log/`):
   - Table (time / event / snapshot) from `GET /api/events`, polled/refreshable.
   - "View" opens the evidence image (`GET /api/events/{id}/snapshot`) in a lightweight
     inline modal (§17 #5 snapshot gallery, satisfied minimally).
5. **Routing + nav shell**: `''` redirects to `live`, `/events` is the event log; a simple
   top nav switches between the two pages.
6. **API-side fix bundled with this slice:** `configs/api.yaml` already declares
   `cors_allowed_origins: ["http://localhost:4200"]` but `api-services/main.py` never wires
   `CORSMiddleware` — the dashboard's `ng serve` (port 4200) would be blocked calling the
   API (port 8000) without it. Add the middleware, sourced from that same config key.
7. **Tests:** Angular's colocated `*.spec.ts` (Karma/Jasmine, the framework's own
   convention — analogous to `ml/tests/`/`api-services/tests/` for the Python side) for the
   API service and both feature components; one new API-side test asserting the CORS header
   is present on a cross-origin request.

## Explicitly out of scope (per spec §3)

- Multi-camera selection UI, ROI drawing, auth/login screens.
- Server-Sent Events (status stays polling-based, per Phase 5's "nice-to-have, not
  required" note).
- Production build/deployment of the Angular app — that's Phase 8.

## Gate → Phase 7

A user can open the dashboard, see the live feed with boxes/labels, trigger a violation (a
`no_helmet` person in frame) and see the alert banner plus a new row appear in the event log
with a viewable snapshot — end to end through the API.
