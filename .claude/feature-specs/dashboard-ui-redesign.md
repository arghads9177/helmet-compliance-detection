# Dashboard UI Redesign — "Control Room" Visual System

**Status:** plan / not yet implemented.
**Scope:** `ui-services/angular/` only. No ML, inference, or API contract changes.
**Depends on:** Phase 5 API (`/api/status`, `/api/events`, `/api/events/{id}/snapshot`,
`/api/stream`, `/api/health`) and Phase 6 dashboard as shipped today.

## 1. Why

The current dashboard is functionally complete but reads as a scaffold: light `slate-50`
page, four flat white stat tiles, a video box, and a plain table. It looks like a demo of
an API, not a product an operator would sit in front of for eight hours.

Two reference designs were supplied. They contribute different things:

**Reference A — industrial VMS console (dark teal-black).** This is the *structure* we
want. What it does that we do not:
- Near-black desaturated background; panels one step lighter; hairline borders instead of
  drop shadows. Video is the brightest thing on screen, which is correct for a camera app.
- Icon + label top navigation, with an identity/avatar cluster on the right.
- A persistent **right-hand "Latest Activity" rail**: thumbnail + title + timestamp +
  source + right-aligned category, with whole rows tinted by severity (red = critical,
  amber = warning).
- Video-first detail view with **floating translucent panels over the feed** ("Options"
  toggles, "Analytics" with live counts and sparklines) rather than beside it.
- A **timeline scrubber** under the video with colored event segments and a legend
  (Alert / Unknown / Movement / No record), plus time-range chips (1m · 10m · 1h · 12h · 24h).
- Labelled bounding boxes drawn over the feed (we already burn ours in server-side).

**Reference B — modern analytics dashboard (purple-navy).** This is the *finish*. What it
contributes:
- Generous rounded cards (~16–20px radius), soft internal padding, restrained elevation.
- Stat cards that pair a big numeral with a **sparkline and a signed delta chip**
  (▲ green / ▼ red) — far more informative than our bare numbers.
- Vivid, glowing multi-series line charts on dark; color used as data, not decoration.
- Pill-shaped dropdown filters, gradient CTA, avatar chips, tabular numerals throughout.

**Target:** Reference A's information architecture rendered with Reference B's polish, in a
palette appropriate to a safety product rather than a crypto exchange.

## 2. Design system

### 2.1 Dark-only

Recommendation: **drop the light theme entirely** rather than support both. This is a
control-room surface, both references are dark, and a single theme halves the styling and
contrast-testing surface for a POC. Revisit only if a stakeholder asks for print/day-shift
use.

### 2.2 Tokens (`src/tailwind.css`, `@theme`)

Replace the current brand/ok/danger block with a full surface + text ramp. Neutral cool
slate, deliberately *not* Reference A's teal-black or Reference B's purple — a safety
product should not tint its neutrals toward a brand hue that competes with red/green
compliance semantics.

| Token | Value | Use |
|---|---|---|
| `--color-surface-0` | `#0B0F14` | app background |
| `--color-surface-1` | `#121821` | cards, nav bar, rail |
| `--color-surface-2` | `#1A2230` | raised: inputs, hover, active nav, table header |
| `--color-surface-3` | `#232C3B` | overlay glass panels on video |
| `--color-line` | `#212B3A` | hairline borders |
| `--color-line-strong` | `#2E3A4D` | dividers that must read |
| `--color-text` | `#E6EDF6` | primary |
| `--color-text-dim` | `#93A1B5` | labels, secondary |
| `--color-text-mute` | `#63718A` | placeholders, disabled |
| `--color-brand-400/500/600` | `#38BDF8` / `#0EA5E9` / `#0284C7` | actions, links, focus, LIVE |
| `--color-ok-400/500/600` | `#4ADE80` / `#22C55E` / `#16A34A` | compliant |
| `--color-warn-400/500` | `#FBBF24` / `#F59E0B` | **new** — grace period / degraded |
| `--color-danger-400/500/600` | `#F87171` / `#EF4444` / `#DC2626` | violation |
| `--color-chart-1/2/3` | `#22D3EE` / `#A78BFA` / `#F472B6` | sparklines & charts only |

Rules:
- Green and red stay **reserved for compliance semantics** (this rule already exists in
  `tailwind.css` — keep it). Cyan-blue is the only decorative accent.
- `--color-warn-*` is new and earns its place: it maps to the debounce/grace-period window
  in `compliance_state`, which today is rendered identically to a hard violation. Reference
  A distinguishes critical (red) from warning (amber) rows the same way.
- Elevation is expressed as `surface` step + 1px `line` border. Shadows only on things that
  actually float (modal, overlay panels, dropdowns).

### 2.3 Type & shape

- Inter (already configured). Add `font-variant-numeric: tabular-nums` globally on metrics
  so polled numbers do not jitter at 1 Hz.
- Scale: metric numerals `text-3xl/32px semibold`; card titles `text-sm semibold`; section
  labels `text-[11px] font-semibold uppercase tracking-[0.08em] text-text-dim`; body
  `text-sm`; meta `text-xs`.
- Radii: cards `rounded-2xl` (16px), controls `rounded-lg`, pills/chips `rounded-full`.
- Spacing: page `px-6 py-5`, card padding `p-5`, grid gap `gap-5`.

### 2.4 Motion

- Transitions 150ms `ease-out` on hover/active only.
- The violation state gets one deliberate animation: a slow `box-shadow` pulse on the video
  panel border (2s), not the current fast `animate-ping` dot everywhere.
- All of it behind `@media (prefers-reduced-motion: reduce)`.

## 3. Layout changes

### 3.1 App shell — `app.html`, `shared/nav/`

From centered `max-w-6xl` to a **full-bleed app frame** (`h-screen`, header + scrollable
main), which is what makes Reference A read as an operations console rather than a webpage.

New top bar, 56px, `surface-1`, hairline bottom border:
- Left: logo mark (keep the helmet glyph, on a subtle gradient tile) + wordmark.
- Center: nav items **with icons**, matching Reference A — Live Monitoring, Event Log.
  Active = `surface-2` fill + `text` color + 2px brand underline.
- Right: system cluster — live clock (`HH:mm:ss`), model-version chip, and a health dot
  fed by `getHealth()` (green/amber/red, tooltip shows `device` + `model_loaded`), then an
  avatar placeholder. Reference A's right cluster is what makes it feel like real software;
  this is the cheap, honest version of it.

> ⚠️ `nav.spec.ts` asserts `querySelectorAll('a').length === 2`. Keep the two routerLinks as
> the only `<a>` elements in the nav (render the logo as a `<div>`, the avatar as a
> `<button>`), or update that assertion to scope to `a[routerLink]`.

### 3.2 Live Monitoring → "Operations"

Grid: `lg:grid-cols-12`, main `col-span-8`, activity rail `col-span-4`.

**a) KPI row (top, spans 12) — 4 upgraded stat cards.** Same four metrics, but each card
becomes: uppercase label + icon · big tabular numeral · **60-second sparkline** · delta chip
vs. the value 60s ago. This is Reference B's stat-card anatomy applied to data we already
poll every second and currently throw away.

- Persons in frame — chart-1, neutral
- Helmet compliant — ok
- No helmet — danger (card gets a faint red inner glow when > 0)
- Violations today — brand, delta vs. previous hour

**b) Video panel (main).** Restyled and re-composed after Reference A:
- Panel header strip: camera chip `Camera 01 · Site Feed`, pulsing **LIVE** badge,
  connection dot, FPS readout right-aligned.
- Feed itself on `#000`, `aspect-video`, rounded, no letterbox seams.
- **Floating glass overlay panel, top-right** (`surface-3/80` + `backdrop-blur`, collapsible
  chevron) titled `DETECTION` — live person / helmet / no-helmet counts and the current
  compliance state. This is Reference A's "ANALYTICS" panel. It replaces the separate
  System Status card, putting live numbers where the operator's eyes already are.
- State chip bottom-left (existing three states, restyled to glass pills).
- Violation: red border glow on the whole panel + the existing bottom alert bar, upgraded
  with the event time and a "View evidence" action that deep-links to the event log.
- The page-level red banner is **removed** — it duplicates the video panel's own alert and
  shoves the layout down 60px every time it fires. (Keep `role="alert"` on the in-panel bar
  so `live-monitoring.spec.ts` and screen readers still find it.)

**c) Activity timeline strip (under the video).** Reference A's scrubber, reduced to what
our data supports: a horizontal 24h band, one colored tick per event from `/api/events`
(red = violation), hour gridlines and labels, range chips `1h · 6h · 12h · 24h`, and a
legend. Hover = tooltip with time + snapshot thumbnail; click = open that event's modal.
**Not** a playback scrubber — we have no recorded video to seek. Label it "Event Timeline"
so it does not promise seeking.

**d) Latest Activity rail (right).** Direct port of Reference A's feed, replacing the
current System Status card:
- Header + `Type: All` pill filter (the `Camera:` filter is omitted — single camera).
- Rows: 48×32 snapshot thumbnail · event title · relative time (`2m ago`) · `Camera 01`
  sub-label · right-aligned category tag. Violation rows carry a red left border and a
  faint red tint, exactly as Reference A tints its critical rows.
- Newest row animates in with a brief highlight.
- Thumbnails `loading="lazy"`, capped at 8 rows, "View all" footer link → `/events`.
- Empty state: icon + "No activity recorded".
- Bottom of the rail: a compact `SYSTEM` card absorbing what's left of the old panel —
  model version, device, uptime, last violation.

### 3.3 Event Log

- Header row: title + total count chip, plus pill filters (time range, event type) and a
  search field. Filtering is client-side over the fetched page — no API change.
- Table on `surface-1`: sticky `surface-2` header, hairline row dividers, hover raises the
  row to `surface-2`. New leading columns: severity dot and a **snapshot thumbnail** (the
  single biggest readability win — Reference A never shows an event without an image).
  Time column shows absolute + relative. Detections render as small class chips
  (`no_helmet ×2`) rather than "2 detection(s)". "View" becomes a ghost icon button.
- Modal: darker glass backdrop, `surface-1` frame, image on the left, **metadata sidebar**
  on the right (event id, camera, timestamp, per-detection class + confidence bars, model
  version), Esc to close, ← / → to step through adjacent events.

## 4. New front-end code

No new npm dependencies. Charts are hand-rolled inline SVG — a sparkline is ~40 lines and a
charting library (ngx-charts, Chart.js) would add 100–200 kB for two spark shapes and a tick
strip. Revisit only if real time-series charts are added later.

| Path (under `src/app/`) | Purpose |
|---|---|
| `shared/ui/card/` | panel shell: title, actions slot, padding variants |
| `shared/ui/stat-card/` | label + numeral + sparkline + delta chip |
| `shared/ui/sparkline/` | inline SVG polyline from `number[]`, area fill, glow |
| `shared/ui/badge/` | status pill — `ok` / `warn` / `danger` / `neutral` / `live` |
| `shared/ui/empty-state/` | icon + message, used by rail, table, timeline |
| `shared/ui/pill-select/` | Reference-style filter dropdown |
| `features/live-monitoring/components/video-panel/` | feed + overlays + alert state |
| `features/live-monitoring/components/detection-overlay/` | floating glass panel |
| `features/live-monitoring/components/event-timeline/` | 24h tick strip + legend |
| `features/live-monitoring/components/activity-rail/` | Latest Activity feed |
| `features/event-log/components/event-modal/` | extracted, with metadata sidebar |
| `core/services/metrics-history.service.ts` | ring buffer (120 samples) of status polls |
| `core/pipes/relative-time.pipe.ts` | `2m ago` |

`MetricsHistoryService` is the only piece of new logic: it subscribes to the existing 1 Hz
status poll, keeps a bounded ring buffer of `{t, persons, helmet, noHelmet, fps}`, and
exposes computed signals for each sparkline series and delta. Everything else the redesign
needs is already in `StatusResponse` and `EventRecord`.

## 5. Sequencing

Each step is independently reviewable and leaves the app working.

1. **Tokens + shell** — rewrite the `@theme` block, restyle `app.html` and `nav`. Existing
   pages will look wrong-but-functional on dark; that's expected and fixed in step 3.
2. **UI primitives** — card, badge, sparkline, empty-state, pill-select, with unit specs.
3. **`MetricsHistoryService`** + KPI row on the new stat cards.
4. **Video panel** — extract component, glass overlay, violation glow, remove page banner.
5. **Activity rail** + `RelativeTimePipe`.
6. **Event timeline strip.**
7. **Event Log** table restyle + modal with metadata sidebar.
8. **Polish pass** — reduced-motion, focus rings, responsive collapse, contrast audit.

Steps 1–4 alone deliver most of the perceived change; 5–7 are what make it look like
Reference A rather than a recolored version of today.

## 6. Responsive

Desktop-first (it's a control-room surface), but must not break on a laptop or tablet:
- `< 1280px`: rail drops to `col-span-12` beneath the video; KPI row stays 4-up.
- `< 1024px`: KPI row 2×2; overlay detection panel collapses to a single summary chip.
- `< 768px`: nav labels → icons only; event table switches to stacked cards; timeline scrolls
  horizontally in its own container.

## 7. Accessibility

- Every surface/text pair must clear 4.5:1 (3:1 for ≥24px numerals). `text-mute` on
  `surface-1` is the pair most likely to fail — verify before it ships.
- Status is never color-alone: every compliance state keeps its icon and text label.
- Visible focus ring (`ring-2 ring-brand-400 ring-offset-2 ring-offset-surface-0`) on all
  interactive elements — currently missing on the dark nav.
- `role="alert"` stays on the violation bar; `aria-live="polite"` on the activity rail so a
  new event is announced once, not on every 5s poll.
- Modal: focus trap, Esc to close, focus restored to the triggering button.

## 8. Risks

- **Test breakage.** `nav.spec.ts` (anchor count) and `live-monitoring.spec.ts` (banner via
  `[role="alert"]`, `img[alt="Live annotated camera feed"]`) are coupled to the current DOM.
  Preserve the `alt` text and the `role`; update the anchor assertion. Every extracted
  component lands with its own spec, per CLAUDE.md.
- **Thumbnail load storm.** The rail and table each issue one `/api/events/{id}/snapshot`
  request per row. Cap rows, `loading="lazy"`, and let the browser cache; if the API sets no
  cache headers on snapshots, add them (immutable — snapshots never change).
- **Re-render cost at 1 Hz.** Sparklines must be `OnPush` + signal-driven with a bounded
  buffer, or the status poll will re-render four SVGs every second.
- **MJPEG on dark.** A letterboxed stream shows the panel background; force the feed's own
  box to `#000` so the bars read as intentional.

## 9. Explicitly out of scope

Present in the references, absent from our data — do not build these:
- Multi-camera grid, camera switching, location filters (single camera).
- Playback, seeking, speed control, "3d 17h 11m" recording buffers (no stored video).
- Face recognition, plate recognition, ArUco, queue detection, workspace activity
  (different models entirely).
- Auth, user avatars with real identities, admin/reporting/designer sections.
- Client-side bounding-box rendering — ours are burned into the MJPEG server-side.
