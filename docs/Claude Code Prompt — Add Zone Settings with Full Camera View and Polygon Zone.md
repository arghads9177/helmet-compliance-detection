# Claude Code Task: Add Configurable Zone Settings to the Existing Helmet Compliance Detection App

You are working on the **existing Helmet Compliance Detection POC**. The application is already implemented and working.

The goal of this task is to **extend the existing application**, not redesign or rebuild it.

The new feature must allow the user to choose between:

1. **Full Camera View** — default
2. **Polygon Zone Selection**

The existing behavior must remain unchanged when **Full Camera View** is selected.

When **Polygon Zone Selection** is selected, the user must be able to visually define a polygon zone on the camera view. The selected polygon must be stored permanently and reused automatically in future application runs. Detection and tracking must then operate only within that configured polygon zone.

The existing helmet detection, person tracking, temporal/consecutive-frame decision logic, alert generation, snapshot capture, event logging, REST API, and Angular UI must continue to work.

---

# 1. First: Inspect the Existing Repository

Before changing any code:

1. Inspect the complete repository.
2. Inspect the current Git branch and working tree.
3. Do not overwrite or discard existing uncommitted changes.
4. Understand the existing backend architecture.
5. Understand the existing Angular frontend architecture.
6. Identify the current camera stream implementation.
7. Identify the current YOLO inference pipeline.
8. Identify the current person tracking implementation.
9. Identify the current helmet/no-helmet temporal decision logic.
10. Identify the existing configuration mechanism.
11. Identify the existing database/schema.
12. Identify the existing event model.
13. Identify the existing REST APIs.
14. Identify how snapshots are stored.
15. Identify how the live camera UI is rendered.
16. Identify how alerts and event logs are displayed.

Treat the **actual repository implementation as the source of truth**.

Do not assume filenames, classes, services, or APIs from previous specifications.

---

# 2. Create a New Git Branch

Create a dedicated feature branch before implementation.

Suggested branch:

```text
feature/helmet-zone-settings
```

Use an equivalent project-appropriate branch name if the repository has an established naming convention.

Do not reset, stash, delete, or overwrite existing user changes without explicit instruction.

---

# 3. Core Requirement

Add a new **Zone Settings** page to the existing application.

The page must provide exactly two operating modes:

```text
Zone Detection Mode

○ Full Camera View
○ Polygon Zone Selection
```

### Default

The default mode must be:

```text
Full Camera View
```

This is extremely important.

If the user has never configured a polygon, the application must behave exactly as it currently behaves.

---

# 4. Full Camera View Mode

When:

```text
Full Camera View
```

is selected:

- The entire visible camera frame is the detection area.
- No polygon filtering is applied.
- Existing person detection behavior must remain unchanged.
- Existing person tracking must remain unchanged.
- Existing helmet/no-helmet classification must remain unchanged.
- Existing consecutive-frame/temporal validation must remain unchanged.
- Existing alert behavior must remain unchanged.
- Existing snapshot behavior must remain unchanged.
- Existing event logging must remain unchanged.

Conceptually:

```text
Camera Frame
      │
      ▼
Entire Frame
      │
      ▼
Detection
      │
      ▼
Tracking
      │
      ▼
Helmet Compliance Decision
      │
      ▼
Alert / Event
```

The new zone feature must **not accidentally change the current behavior** of this mode.

---

# 5. Polygon Zone Selection Mode

When the user selects:

```text
Polygon Zone Selection
```

the application must allow the user to configure a polygon visually.

The user should be able to:

1. Open Zone Settings.
2. Select Polygon Zone Selection.
3. See the camera frame.
4. Click points on the camera frame.
5. Create a polygon.
6. Review the polygon visually.
7. Clear/reset the polygon if required.
8. Save the polygon.
9. The saved polygon becomes the active detection zone.

Example:

```text
┌─────────────────────────────────────┐
│                                     │
│        ●──────────────●             │
│       /                \            │
│      /                  \           │
│     ●                    ●          │
│      \                  /           │
│       └───────●────────┘            │
│                                     │
└─────────────────────────────────────┘
```

The polygon should be clearly visible before saving.

---

# 6. Polygon Configuration Must Be Persistent

The polygon configuration must be stored permanently.

It must survive:

- Browser refresh
- Angular application restart
- FastAPI restart
- Computer restart
- Application restart

The user should **not have to redraw the polygon every time the application starts**.

After restarting the application:

```text
Load Saved Configuration
        ↓
Zone Mode = Previous Saved Mode
        ↓
If Polygon Mode:
    Load Saved Polygon
        ↓
Use Polygon Automatically
```

However, because **Full Camera View must be the default for a new/unconfigured installation**, define the following behavior:

### First installation / no configuration

```text
mode = full_camera
polygon = null
```

### After user saves Polygon Zone

```text
mode = polygon
polygon = saved coordinates
```

### After user explicitly switches back to Full Camera View

```text
mode = full_camera
```

The saved polygon may be retained for future use, but it must not be active while Full Camera View is selected.

This allows the user to switch between the two modes without having to redraw the polygon.

---

# 7. Recommended Configuration Model

Inspect the existing configuration mechanism first.

Reuse it if possible.

The logical configuration should support something similar to:

```json
{
  "zoneMode": "full_camera",
  "polygon": {
    "name": "Helmet Safety Zone",
    "points": [
      [120, 180],
      [900, 160],
      [1050, 650],
      [100, 680]
    ]
  }
}
```

Possible values:

```text
zoneMode:
    full_camera
    polygon
```

If no polygon has ever been configured:

```json
{
  "zoneMode": "full_camera",
  "polygon": null
}
```

Do not blindly use JSON if the existing application already has an appropriate YAML, database, or other configuration mechanism.

Use the existing project's conventions.

---

# 8. Important: Camera Resolution and Polygon Coordinates

The polygon is selected visually on the camera frame.

Therefore, carefully handle the relationship between:

- Actual camera frame resolution
- Backend processing resolution
- Angular displayed video dimensions
- Browser rendering dimensions
- Polygon coordinates

Do not store raw browser/display coordinates if they cannot be correctly mapped back to the actual camera frame.

For example, if the actual frame is:

```text
1920 × 1080
```

but the browser displays it at:

```text
960 × 540
```

a click at:

```text
480, 270
```

must be converted correctly to the corresponding camera-frame coordinate.

The implementation plan must explicitly define this coordinate transformation.

---

# 9. Polygon Validation

The application must validate the polygon before saving.

At minimum:

- Minimum number of points must be defined.
- Points must be within the camera frame.
- Polygon must be valid/non-degenerate.
- Self-intersecting polygons should be rejected or clearly handled.
- Duplicate consecutive points should not be accepted.
- The polygon must have sufficient area.

The user should receive a clear validation message if the polygon is invalid.

Example:

```text
Please select at least 3 points to create a valid polygon.
```

or:

```text
Invalid polygon. Please select a non-self-intersecting zone.
```

Keep validation appropriate for the POC.

Do not introduce unnecessarily complex geometry processing.

---

# 10. Polygon Editing Experience

The Zone Settings page should provide a professional configuration experience.

Recommended controls:

```text
Zone Settings

Detection Area

(●) Full Camera View
(○) Polygon Zone Selection

[ Camera Preview ]

[Polygon points shown here]

[ Clear Zone ]   [ Save Zone ]
```

When Full Camera View is selected:

- Polygon editing controls can be disabled/hidden.
- The camera preview can still be displayed.
- The user should understand that the entire camera frame is active.

When Polygon Zone Selection is selected:

- Polygon drawing becomes enabled.
- Existing saved polygon should be loaded and displayed if one exists.
- The user should be able to modify the existing polygon.
- Clear should remove the current draft from the UI.
- Save should persist the new polygon.

---

# 11. Existing Saved Polygon Must Be Editable

If a polygon already exists and the user selects:

```text
Polygon Zone Selection
```

the previously saved polygon should automatically appear.

The user should be able to:

- Move/edit points if practical.
- Clear the existing polygon.
- Draw a new polygon.
- Save the updated polygon.

Do not require the user to manually recreate an existing zone.

---

# 12. Zone Mode Switching

Define the exact behavior carefully.

### Full Camera → Polygon

```text
User selects Polygon Zone Selection
        ↓
Load saved polygon if available
        ↓
User creates/edits polygon
        ↓
Save
        ↓
Polygon becomes active
```

### Polygon → Full Camera

```text
User selects Full Camera View
        ↓
Polygon becomes inactive
        ↓
Entire camera frame becomes detection area
```

Do not delete the saved polygon when switching to Full Camera View.

The polygon should remain available for future reuse.

### Polygon → Polygon

If the user edits the polygon:

```text
Existing polygon
      ↓
Modify
      ↓
Save
      ↓
New polygon becomes active
```

---

# 13. Runtime Detection Behavior

The runtime detection pipeline should become logically:

```text
Camera Frame
      │
      ▼
YOLO Detection
      │
      ▼
Person Tracking
      │
      ▼
Determine Active Detection Area
      │
      ├───────────────┐
      │               │
Full Camera       Polygon Zone
      │               │
      │               ▼
      │        Zone Membership
      │               │
      └───────┬───────┘
              ▼
       Active Persons
              │
              ▼
      Temporal Helmet Logic
              │
              ▼
      Compliance State
              │
              ▼
       Event / Alert
```

The implementation should use the simplest architecture that integrates cleanly with the existing code.

---

# 14. Polygon Zone Filtering

When Polygon Zone mode is active:

**Only people inside the polygon should participate in helmet compliance detection/tracking decisions.**

People outside the polygon should not generate:

- Helmet violation alerts
- Violation snapshots
- Violation events

The preferred zone-membership method should be evaluated based on the existing implementation.

For a full-person bounding box, the recommended representative point is:

```text
Bottom-center of bounding box
```

Example:

```text
        Person
       ┌───────┐
       │       │
       │       │
       │       │
       └───●───┘
           ↑
      bottom-center
```

This is generally preferable because it approximates where the person's feet/contact point are located relative to the floor/ground plane.

However, inspect the actual camera perspective and current implementation before finalizing this approach.

---

# 15. Important Tracking Requirement

The existing/new tracking functionality must continue to work with the selected zone.

When Polygon Zone mode is active:

- Track persons relevant to the polygon.
- Maintain stable `track_id`.
- Maintain per-person helmet compliance state.
- Detect helmet removal while the person remains inside the zone.
- Apply the existing consecutive-frame confirmation logic.
- Generate alerts only for confirmed violations.

For example:

```text
Track #7 enters polygon
        ↓
helmet
        ↓
helmet
        ↓
helmet
        ↓
no_helmet
        ↓
no_helmet
        ↓
no_helmet
        ↓
Confirmed no_helmet
        ↓
Generate violation
```

---

# 16. Important Boundary Behavior

Avoid unstable zone membership when a person is close to the polygon boundary.

For example, avoid:

```text
Frame 1 → inside
Frame 2 → outside
Frame 3 → inside
Frame 4 → outside
```

due only to small bounding-box movements.

Inspect the existing tracking implementation and propose an appropriate simple strategy.

Possible strategies:

- Bottom-center point
- Small boundary tolerance
- Consecutive inside/outside confirmation
- Hysteresis

Choose the simplest robust approach.

Do not over-engineer this feature.

---

# 17. Full Camera View Must Remain Backward Compatible

This is one of the most important acceptance criteria.

If:

```text
zoneMode = full_camera
```

the system must behave as if the zone feature does not exist.

Do not accidentally:

- Restrict detections
- Change track behavior
- Change alert timing
- Change helmet classification
- Change event generation
- Change snapshot generation

The existing workflow should continue to operate normally.

---

# 18. API Requirements

Inspect the existing REST API architecture.

Add only the APIs required for zone configuration.

A logical API design could be:

### Get Zone Settings

```text
GET /api/settings/zone
```

Example:

```json
{
  "mode": "polygon",
  "polygon": {
    "name": "Helmet Safety Zone",
    "points": [
      [120, 180],
      [900, 160],
      [1050, 650],
      [100, 680]
    ]
  }
}
```

### Save Zone Settings

```text
PUT /api/settings/zone
```

Example:

```json
{
  "mode": "polygon",
  "polygon": {
    "name": "Helmet Safety Zone",
    "points": [
      [120, 180],
      [900, 160],
      [1050, 650],
      [100, 680]
    ]
  }
}
```

For Full Camera View:

```json
{
  "mode": "full_camera"
}
```

The exact endpoint names must follow the existing application's API conventions.

Do not create redundant APIs if an existing configuration API can be extended cleanly.

---

# 19. Persistence

The zone settings must have a persistent storage mechanism.

Inspect the existing application and choose the most appropriate option:

### Option A — Existing configuration file

Use this if the application already stores runtime configuration this way.

### Option B — SQLite

Use this if application settings are already persisted in SQLite.

### Option C — Dedicated settings storage

Use this only if neither existing approach is appropriate.

Do not introduce a new database merely to store four polygon points.

The final implementation should be simple and maintainable.

---

# 20. Angular Zone Settings Page

Add a new Angular page/component following the existing application's structure and design conventions.

Suggested route:

```text
/settings/zone
```

or an equivalent route matching the current routing architecture.

The page should include:

### Header

```text
Zone Settings
```

### Mode Selection

```text
Detection Area

○ Full Camera View
○ Polygon Zone Selection
```

### Camera Preview

Display the current camera frame.

### Polygon Editor

Only active when Polygon Zone Selection is selected.

### Action Buttons

```text
Clear
Save Zone
```

### Current State

Display something like:

```text
Active Mode: Polygon Zone
Zone Status: Saved
```

or:

```text
Active Mode: Full Camera View
```

Use the existing Tailwind CSS design system.

---

# 21. Professional UI Requirements

The page should look like an industrial monitoring/configuration application rather than a basic form.

Use:

- Clear section hierarchy
- Proper spacing
- Professional typography
- Status indicators
- Clear primary/secondary actions
- Responsive layout
- Tailwind CSS
- Existing application components where available

Do not introduce a completely different visual language.

The new page must look consistent with:

- Live Monitoring
- Alert UI
- Event Log

---

# 22. Live Monitoring Page

Update the existing Live Monitoring page so the active zone mode is visually clear.

### Full Camera View

Show:

```text
Detection Area: Full Camera View
```

No polygon overlay is necessary unless useful.

### Polygon Zone

Show:

```text
Detection Area: Helmet Safety Zone
```

and render the polygon over the camera view.

The active polygon should be visible so the operator understands exactly where detection/tracking is occurring.

---

# 23. Detection Visualization

When Polygon Zone mode is active, the live view should ideally show:

```text
┌─────────────────────────────────────┐
│                                     │
│      Polygon Safety Zone            │
│       ┌───────────────┐             │
│       │               │             │
│       │ Track #7      │             │
│       │ NO HELMET     │             │
│       │               │             │
│       └───────────────┘             │
│                                     │
│ Person outside zone → ignored       │
└─────────────────────────────────────┘
```

People outside the active polygon should not be treated as active compliance subjects.

If they are still visually displayed by the existing detection overlay, make it clear that they are outside the active detection area.

---

# 24. Event Logging

Existing event logging must continue working.

When Polygon Zone mode is active, consider adding zone-related information to events if the existing event model supports extension.

For example:

```json
{
  "eventType": "HelmetViolation",
  "trackId": 7,
  "zoneMode": "polygon",
  "zoneName": "Helmet Safety Zone",
  "timestamp": "2026-08-12T17:30:20"
}
```

When Full Camera View is active:

```json
{
  "eventType": "HelmetViolation",
  "zoneMode": "full_camera",
  "timestamp": "2026-08-12T17:30:20"
}
```

Do not unnecessarily modify historical event records.

---

# 25. Snapshot Requirements

When a violation occurs in Polygon Zone mode, the evidence snapshot should ideally show:

- Full camera frame
- Active polygon
- Violating person's bounding box
- Track ID
- Helmet/no-helmet status
- Timestamp

This makes it clear why the event was generated.

When Full Camera View is active, preserve the existing snapshot behavior.

---

# 26. Configuration Loading at Startup

At backend startup:

```text
Load Zone Settings
        ↓
If no settings exist:
    Full Camera View
        ↓
If saved mode = full_camera:
    Entire frame active
        ↓
If saved mode = polygon:
    Load polygon
        ↓
Validate polygon
        ↓
Activate polygon
```

If a saved polygon is invalid or corrupted:

- Do not crash the application.
- Log a clear error.
- Fall back safely to Full Camera View.
- Make the configuration error visible to the operator where appropriate.

---

# 27. Runtime Configuration Changes

Define what happens if the user changes the active zone while the camera is running.

Recommended behavior:

```text
User saves new zone configuration
        ↓
Backend updates active configuration
        ↓
Current detection pipeline uses new configuration
        ↓
Existing tracks are safely reset/re-evaluated
        ↓
New zone becomes active
```

This is important.

Do not allow tracks created under one zone configuration to incorrectly continue under a different zone configuration.

When the active detection area changes, evaluate whether existing tracking state should be cleared.

For the POC, the safest approach is likely:

```text
Zone configuration changed
        ↓
Reset active tracking/compliance state
        ↓
Begin fresh tracking under new zone
```

Use this unless repository analysis identifies a better approach.

---

# 28. Switching Modes Must Reset Runtime State Safely

When changing:

```text
Full Camera View
        ↕
Polygon Zone
```

the system should not carry stale compliance state between detection modes.

For example:

```text
Full Camera View
Track #7 → NON_COMPLIANT

User switches to Polygon Zone

↓

Reset active tracking state

↓

Start new tracking state for Polygon Zone
```

This prevents incorrect alerts caused by stale `track_id` state.

---

# 29. Testing Requirements

Add tests for:

## Configuration

- No configuration → Full Camera View
- Saved Full Camera View loads correctly
- Saved Polygon loads correctly
- Polygon persists after restart
- Polygon can be updated
- Polygon can be cleared
- Switching to Full Camera retains saved polygon but disables it

## Polygon Validation

- Three points accepted
- Less than three points rejected
- Invalid coordinates rejected
- Degenerate polygon rejected
- Self-intersecting polygon handled appropriately

## Zone Membership

- Person inside polygon → processed
- Person outside polygon → ignored
- Person near boundary → stable behavior
- Person enters polygon → tracking begins
- Person exits polygon → tracking ends/reset appropriately

## Tracking

- Multiple persons inside polygon
- Independent track IDs
- Track persistence
- Temporary detection loss
- Track reset after zone change

## Helmet Compliance

- Helmet → no alert
- Confirmed no-helmet → alert
- Temporary misclassification → no false alert
- Helmet removal → violation
- No duplicate violation for active state
- Compliance recovery → state reset

## Mode Compatibility

Full Camera View must reproduce the existing behavior.

This should be explicitly covered by regression tests.

---

# 30. Database Migration Requirements

Inspect the current database schema.

If configuration is stored in SQLite:

- Add the minimum required schema.
- Do not unnecessarily modify event tables.
- Preserve all existing events.

If configuration is stored outside the database:

- Reuse the existing mechanism.

If a migration is necessary:

- Provide an explicit migration strategy.
- Ensure existing installations continue to work.

---

# 31. Do Not Over-Engineer

This is still a POC.

Do not introduce:

- Multi-zone support
- Complex GIS functionality
- Multiple cameras
- User-specific zone configurations
- Cloud configuration storage
- Microservices
- Kubernetes
- Complex authorization
- Unnecessary frontend libraries

The architecture should remain simple.

The required capability is:

```text
One Camera
     +
One Active Detection Area
     +
Two Modes:
    Full Camera
    Polygon
```

---

# 32. Important Existing Functionality to Preserve

The following must continue working:

- Single mobile/IP camera
- YOLOv11 helmet/no-helmet detection
- Person tracking
- Track IDs
- Consecutive-frame helmet decision
- Helmet removal detection
- Alert generation
- Duplicate alert prevention
- Evidence snapshots
- Timestamp recording
- Event logging
- SQLite persistence
- REST API
- Angular dashboard
- Tailwind CSS
- Camera status
- Event history

The new Zone Settings feature should be an incremental extension of these capabilities.

---

# 33. Recommended Final Architecture

The target architecture should conceptually become:

```text
                         ┌──────────────────────┐
                         │   Zone Settings UI   │
                         │                      │
                         │ Full Camera View     │
                         │ Polygon Zone         │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │ Persistent Settings  │
                         │                      │
                         │ mode                 │
                         │ polygon coordinates  │
                         └──────────┬───────────┘
                                    │
                                    ▼
Camera Stream ──────────────► Frame Processing
                                    │
                                    ▼
                              YOLO Detection
                                    │
                                    ▼
                                Tracking
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │ Active Zone Filter   │
                         │                      │
                         │ Full Frame           │
                         │       OR             │
                         │ Polygon              │
                         └──────────┬───────────┘
                                    │
                                    ▼
                           Active Person Tracks
                                    │
                                    ▼
                       Temporal Helmet Evaluation
                                    │
                                    ▼
                         Compliance State Machine
                                    │
                                    ▼
                           Violation Event Engine
                              │            │
                              ▼            ▼
                          Snapshot       SQLite
                              │            │
                              └──────┬─────┘
                                     ▼
                               REST / SSE
                                     │
                                     ▼
                              Angular Dashboard
```

Adapt this architecture to the actual repository after inspection.

---

# 34. Implementation Plan Required From Claude Code

Before coding, produce a detailed plan containing:

## A. Current Architecture

Explain the actual current implementation.

## B. Files to Modify

For each file:

```text
File:
Current responsibility:
Required change:
Reason:
```

Use actual repository paths.

## C. New Files

Only list files that are genuinely necessary.

## D. Zone Settings Data Model

Define the exact structure.

## E. Persistence Strategy

Explain where and how the settings are stored permanently.

## F. API Design

Define the exact endpoints and request/response structures.

## G. Angular Design

Define:

- Route
- Component
- Services
- Models
- Polygon drawing mechanism
- UI state
- Save/load behavior

## H. Backend Design

Define:

- Configuration service
- Zone service
- Runtime integration
- Validation
- State reset behavior

## I. Detection Pipeline Changes

Show exactly where zone filtering is introduced.

## J. Tracking Changes

Explain how tracking interacts with the active zone.

## K. State Management

Explain what happens when the zone configuration changes.

## L. Testing Plan

Include backend, frontend, integration, and regression tests.

## M. Migration Plan

If required.

## N. Implementation Sequence

Provide a safe step-by-step order.

---

# 35. Acceptance Criteria

The implementation is complete only when all of the following are true:

### Default Behavior

- [ ] A fresh installation defaults to Full Camera View.
- [ ] Existing helmet detection behavior remains unchanged.
- [ ] Existing tracking behavior remains unchanged.
- [ ] Existing temporal decision logic remains unchanged.
- [ ] Existing alerts continue to work.
- [ ] Existing event logging continues to work.

### Zone Settings

- [ ] A Zone Settings page exists.
- [ ] Full Camera View is available.
- [ ] Polygon Zone Selection is available.
- [ ] Full Camera View is the default for new installations.
- [ ] Existing polygon configuration is loaded when Polygon mode is selected.
- [ ] User can create a polygon.
- [ ] User can clear a polygon.
- [ ] User can modify an existing polygon.
- [ ] User can save a polygon.
- [ ] Saved polygon persists across application restarts.

### Polygon Mode

- [ ] Only persons inside the polygon participate in detection/tracking decisions.
- [ ] Persons outside the polygon do not generate helmet violations.
- [ ] Polygon is visible on the live monitoring page.
- [ ] Track IDs work correctly inside the polygon.
- [ ] Helmet removal is detected for tracked persons inside the polygon.
- [ ] Consecutive-frame validation continues to prevent false alerts.

### Mode Switching

- [ ] Full Camera → Polygon works.
- [ ] Polygon → Full Camera works.
- [ ] Switching modes does not delete the saved polygon.
- [ ] Changing the active zone safely resets/re-evaluates runtime tracking state.
- [ ] No stale track state causes false alerts after a zone change.

### Persistence

- [ ] Configuration survives backend restart.
- [ ] Configuration survives frontend restart.
- [ ] Configuration survives machine restart.
- [ ] Corrupt/invalid configuration fails safely to Full Camera View.

### Regression

- [ ] Existing event history remains accessible.
- [ ] Existing snapshots remain accessible.
- [ ] Existing REST APIs continue working where applicable.
- [ ] Existing Angular pages continue working.
- [ ] No unrelated functionality is broken.

---

# 36. Final Instruction

Do not redesign the existing application.

Do not replace the current helmet detection model.

Do not remove the existing tracking and temporal decision functionality.

Implement the Zone Settings feature as an incremental extension.

The most important behavioral rule is:

```text
NEW INSTALLATION
       ↓
Full Camera View
       ↓
Existing behavior exactly as before
```

and:

```text
User selects Polygon Zone
       ↓
Create / Edit Polygon
       ↓
Save Permanently
       ↓
Polygon becomes active
       ↓
Detection + Tracking only for persons inside polygon
```

and:

```text
User switches back to Full Camera View
       ↓
Polygon becomes inactive
       ↓
Entire camera frame becomes active
       ↓
Saved polygon remains available for future use
```

First inspect the repository and create the feature branch.

Then produce the implementation plan.

After the plan is approved, implement the feature incrementally with tests and verify that **Full Camera View remains fully backward compatible**.