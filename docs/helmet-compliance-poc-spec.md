# Helmet Compliance Detection (POC)

**Version:** 1.1
**Document Type:** Functional Specification (POC)
**Objective:** Build an end-to-end Proof of Concept (POC) that demonstrates real-time helmet compliance detection using a single mobile camera stream and a custom fine-tuned YOLOv11 model.

---

# 1. Project Overview

## Project Name

**Helmet Compliance Detection (POC)**

## Business Problem

Industrial facilities require workers entering restricted or hazardous areas to wear safety helmets. Manual monitoring is inefficient and prone to human error.

The objective of this POC is to automatically detect workers entering the camera view without wearing a safety helmet and immediately generate an alert with supporting evidence.

Unlike the production system, this POC focuses on demonstrating the complete AI workflow from dataset preparation to real-time inference.

---

# 2. POC Objectives

The POC should demonstrate the following capabilities:

- Prepare a dataset in two phases (public dataset bootstrap + mobile camera recordings)
- Fine-tune a pretrained YOLOv11 model
- Detect helmet compliance in real time
- Identify people wearing helmets
- Identify people not wearing helmets
- Generate alerts only for helmet violations
- Capture evidence snapshots
- Record timestamps
- Generate event logs
- Expose REST APIs
- Display alerts and event history in an Angular dashboard

---

# 3. Scope

## Included

- Single live camera stream
- Two-phase custom dataset preparation
- YOLOv11 fine-tuning
- Helmet compliance detection
- Violation alert generation
- Evidence snapshot capture
- Event logging
- REST APIs
- Angular Dashboard

## Excluded

The following features are intentionally excluded from the POC:

- Multiple CCTV streams
- Polygon-based ROI
- Multiple restricted zones
- Person tracking
- Face recognition
- User authentication
- PPE detection other than helmets
- SMS/Email/WhatsApp notifications
- Analytics dashboard
- Docker/Kubernetes deployment
- Production monitoring

---

# 4. Solution Architecture

The system uses a **single fine-tuned YOLOv11 model**.

Unlike traditional approaches that separately detect humans and helmets, this POC trains YOLO to directly classify each detected person as either:

```
helmet
```

or

```
no_helmet
```

Each bounding box represents an entire person.

This simplifies inference, improves performance, and removes the need for person-helmet association logic.

---

# 5. High-Level Workflow

```text
Collect Videos & Images
          │
          ▼
Extract Frames
          │
          ▼
Annotate Dataset
          │
          ▼
Prepare YOLO Dataset
          │
          ▼
Fine-tune YOLOv11
          │
          ▼
Export Best Model
          │
          ▼
FastAPI Inference Service
          │
          ▼
Mobile Camera Stream
          │
          ▼
Helmet Compliance Detection
          │
          ▼
Violation?
      │
      ├── No
      │      │
      │      ▼
      │ Continue Monitoring
      │
      ▼
Yes
      │
      ▼
Capture Snapshot
      │
      ▼
Create Event
      │
      ▼
Store Event
      │
      ▼
Notify Angular Dashboard
```

---

# 6. Dataset Preparation

The dataset is built in **two phases**. Phase 1 uses a public dataset to validate the complete pipeline immediately. Phase 2 adds domain-matched mobile recordings to produce the final demo model.

---

## 6.1 Dataset Strategy Overview

| Phase | Source | Purpose | Timeline |
|-------|--------|---------|----------|
| Phase 1 | Kaggle public dataset (relabeled) | Validate the full pipeline: conversion → training → export → inference | Immediate |
| Phase 2 | Mobile phone recordings | Domain-matched data for the final demo model | +1–2 days |

The pipeline (conversion scripts, `dataset.yaml`, training configuration, export, inference service) is built and proven in Phase 1. Phase 2 data slots into the proven pipeline and the model is retrained.

---

## 6.2 Phase 1 — Public Dataset Bootstrap

### Source

**Safety Helmet and Reflective Jacket** (Kaggle, user `niravnaik`)

- 10,500 images, YOLO format, pre-split 70/15/15 (train/test/val)
- Original classes: `safety_helmet`, `reflective_jacket`
- Bounding boxes cover the **equipment**, not the person

### Subset Selection

Use a diverse subset of **1,000–1,500 images**. Do not relabel all 10,500 images.

### Semi-Automated Relabeling Pipeline

The original labels do not match the POC annotation policy (full-person boxes, two classes). Convert them as follows:

```text
Run pretrained yolo11n.pt (COCO) on each image
          │
          ▼
Keep class-0 (person) detections, confidence ≥ 0.4
          │
          ▼
For each person box:
    safety_helmet box center inside upper ~30% of person box?
          │
          ├── Yes → label person box as: helmet
          │
          └── No  → label person box as: no_helmet
          │
          ▼
Discard all reflective_jacket annotations
          │
          ▼
Import auto-generated labels into CVAT
          │
          ▼
Human review pass (fix occlusions, overlaps, helmet-in-hand)
          │
          ▼
Export final YOLO labels
```

The conversion logic shall be implemented as a reusable module with a CLI entry point and unit tests, so it can be reapplied to other public sources.

### Class Balance Audit

Before training, audit the converted subset:

- Count `helmet` vs `no_helmet` person boxes.
- The source dataset is biased toward compliant workers; `no_helmet` examples are expected to be scarce.

### Supplementing `no_helmet`

If the audit confirms `no_helmet` scarcity:

- Harvest images containing the `head` (unhelmeted) class from the **SHWD** (Safety Helmet Wearing Dataset).
- Run them through the same conversion pipeline.

Target balance: no worse than **65 / 35** between the two classes.

### Expectation

The Phase 1 model validates the pipeline. Internet construction-site photos differ from the mobile camera domain, so mediocre live-stream accuracy at this stage is acceptable.

---

## 6.3 Phase 2 — Mobile Camera Recordings

Domain-matched data recorded with the same camera type used for inference.

### Recording Plan

- 10–15 clips, 1–2 minutes each
- Subjects walking in and out of frame
- With and without helmets
- Varying distances, angles, and lighting
- Include hard cases: helmet carried in hand, person facing away, partial occlusion
- Include single-person and multi-person scenes

### Frame Extraction

Extract images from recorded videos:

- Every 5th frame (high movement)
- Every 10th frame (low movement)

### Annotation

- Annotate in CVAT using video interpolation: annotate every ~10th frame, interpolate between, then review.
- Phase 2 data should contribute roughly **30–40%** of the final dataset.

---

## 6.4 Annotation Policy

Each visible person is annotated with **one bounding box covering the entire person**, classified as:

```
helmet
```

or

```
no_helmet
```

Rules:

| Case | Policy |
|------|--------|
| Helmet worn on head | `helmet` |
| No helmet on head | `no_helmet` |
| Helmet carried in hand / under arm | `no_helmet` |
| Person facing away, helmet visible on head | `helmet` |
| Truncated person at frame edge | Annotate only if head and torso are visible; otherwise skip |
| Reflective jackets, other PPE | Not annotated |

Truncation policy must be applied **uniformly** across all sources.

---

## 6.5 Background Negatives

Include **5–10%** background-only images (no people) to reduce false positives.

- A negative image has an **empty label file** (zero-byte `.txt` with the same name). No third class is added — `dataset.yaml` contains exactly two classes.
- Prefer **hard negatives**: unattended helmets on tables or shelves, high-vis jackets on hooks, mannequins, posters containing people, machinery from the deployment scene.
- After dataset assembly, verify the training log's dataset scan reports the expected background count (e.g. `... images, N backgrounds, 0 corrupt`) — some conversion tools silently drop images without annotations.

---

## 6.6 Split Policy

- **Phase 1 (Kaggle):** keep the dataset's original train/val/test split boundaries.
- **Phase 2 (recordings):** split **by source video** — all frames from one clip go entirely into train, val, or test. Never split frames of the same video across sets (near-duplicate leakage inflates validation metrics).
- Commit the split definitions (file lists) to the repository; they are small and make the splits reproducible.

---

## 6.7 Dataset Targets

| Property | Target |
|----------|--------|
| Total annotated images | 1,500–3,000 |
| Class balance (`helmet` / `no_helmet`) | ≥ 65 / 35, closer to balanced preferred |
| Background negatives | 5–10% of total |
| Phase 2 (domain) share | 30–40% of total |
| Multi-person images | Included in all splits |

---

## 6.8 Dataset Structure

```text
helmet_dataset/

images/
├── train/
├── val/
└── test/

labels/
├── train/
├── val/
└── test/

dataset.yaml
```

`dataset.yaml` defines exactly two classes:

```yaml
nc: 2
names:
  0: helmet
  1: no_helmet
```

---

## 6.9 Dataset Provenance

Record in `data/README.md`:

- Source of each subset (Kaggle dataset URL, SHWD, recording session dates)
- Labeling tool and conversion script version used
- Class definitions and annotation policy version
- Known issues (e.g. auto-conversion error patterns found during review)

A trained model's metadata must reference the exact dataset version it was trained on.

---

# 7. Model Training

## Base Model

```
YOLOv11n (Pretrained)
```

---

## Fine-Tuning

Train the pretrained YOLOv11 model using the custom dataset.

Training is performed in two rounds, matching the dataset phases:

- **Round 1:** fine-tune on the Phase 1 (public) dataset to validate the training and export pipeline.
- **Round 2:** retrain on the combined Phase 1 + Phase 2 dataset to produce the final demo model.

Output Classes

```
helmet
no_helmet
```

The exported model will be used directly during inference.

---

# 8. Functional Requirements

## FR-1 Live Camera Stream

The system shall support a single live camera stream.

For the POC:

- Mobile phone camera
- IP Webcam
- HTTP/MJPEG stream

Example

```
http://192.168.x.x:8080/video
```

---

## FR-2 Helmet Compliance Detection

The system shall use the fine-tuned YOLOv11 model to detect people and classify each detected person as:

```
helmet
```

or

```
no_helmet
```

Each detected object represents one person.

---

## FR-3 Compliance Status

### Compliant

```
helmet
```

No alert.

---

### Non-Compliant

```
no_helmet
```

Generate alert.

---

## FR-4 Helmet Violation Event

Generate an event whenever one or more people without helmets appear in the camera view.

---

## FR-5 Duplicate Alert Prevention

If a non-compliant person remains visible, only one event should be generated.

Example

```text
Frame 1

No Person

↓

Frame 20

No Helmet Person Appears

↓

Generate Event

↓

Frame 21-300

Same Person Visible

↓

Ignore
```

---

## FR-6 Reset Logic

When all non-compliant people leave the camera view:

```
NO_VIOLATION
```

The next violation generates a new event.

---

## FR-7 Evidence Snapshot

Whenever a violation occurs:

Save one image containing:

- Full frame
- Bounding boxes
- Class labels
- Timestamp overlay

---

## FR-8 Timestamp Recording

Each event stores:

- Date
- Time

Example

```
2026-07-17
14:10:25
```

---

## FR-9 Event Logging

Each violation generates one event.

Example

| Field | Value |
|--------|--------|
| Event ID | EVT0001 |
| Timestamp | 2026-07-17 14:10:25 |
| Event Type | Helmet Violation |
| Camera | Camera-1 |
| Detection | no_helmet |
| Snapshot | event_001.jpg |

---

## FR-10 REST APIs

### System Status

```
GET /api/status
```

Returns

- Camera Status
- Total Persons
- Helmet Count
- No Helmet Count
- Last Violation Time

---

### Event List

```
GET /api/events
```

Returns

Recent events.

---

### Event Details

```
GET /api/events/{id}
```

Returns

Single event.

---

### Snapshot

```
GET /api/events/{id}/snapshot
```

Returns

Evidence image.

---

### Health Check

```
GET /api/health
```

---

# 9. User Interface

## Page 1 - Live Monitoring

Display

- Live camera stream
- Bounding boxes
- Class labels
- Current system status
- Latest alert banner

Bounding Box Examples

```
Helmet ✔
```

```
No Helmet ✖
```

Latest Alert

```
⚠ Helmet Violation Detected

14:10:25
```

---

## Page 2 - Event Log

Display

| Time | Event | Snapshot |
|------|--------|----------|
|14:10:25|Helmet Violation|View|

Selecting **View** opens the saved evidence image.

---

# 10. Event Lifecycle

```text
Camera Running

↓

Detect People

↓

Fine-tuned YOLO

↓

helmet ?

├── Yes
│
│ Continue Monitoring
│
└── No
      │
      ▼
Generate Event

↓

Capture Snapshot

↓

Store Event

↓

Display Alert

↓

Person Still Visible

↓

Ignore

↓

Person Leaves

↓

Reset

↓

Next Violation

↓

Generate Event
```

---

# 11. Conceptual Project Structure

```text
helmet-compliance-poc/

backend/
│
├── api/
├── detection/
├── inference/
├── services/
├── models/
├── snapshots/
├── logs/
└── config/

training/
│
├── dataset/
├── notebooks/
├── scripts/          # includes dataset conversion CLI (Section 6.2)
├── experiments/
└── weights/

frontend/
│
├── dashboard/
├── events/
└── services/

README.md
```

---

# 12. Event Data Model

```json
{
  "eventId": "EVT00001",
  "cameraId": "CAM001",
  "eventType": "HelmetViolation",
  "detection": "no_helmet",
  "timestamp": "2026-07-17T14:10:25",
  "snapshot": "snapshots/event_001.jpg"
}
```

---

# 13. Alert State Machine

```text
NO_VIOLATION

↓

Detect "no_helmet"

↓

Generate Event

↓

VIOLATION_ACTIVE

↓

Still Visible

↓

Ignore

↓

No Helmet Person Leaves

↓

NO_VIOLATION
```

---

# 14. Non-Functional Requirements

- Process approximately **15–20 FPS** on a GPU or **10–15 FPS** on a modern CPU.
- End-to-end latency should remain below **1 second**.
- Generate only one event per violation.
- Continue monitoring continuously.
- Store configuration externally.
- Maintain detailed application logs.
- Model should achieve acceptable precision and recall for demonstration purposes.

---

# 15. Assumptions

- One fixed camera is used.
- Camera provides sufficient lighting.
- Workers are clearly visible.
- Helmets are visible from the camera angle.
- Fine-tuned YOLO model provides acceptable accuracy.
- Minor false positives are acceptable for the POC.

---

# 16. Technology Stack

| Layer | Technology |
|--------|------------|
| Programming Language | Python 3.11+ |
| Base Model | YOLOv11n (Pretrained) |
| Fine-Tuning Framework | Ultralytics YOLOv11 |
| Dataset Annotation | CVAT or Label Studio |
| Auto-Labeling Assist | Pretrained yolo11n.pt (COCO person detection) |
| Video Processing | OpenCV |
| Backend Framework | FastAPI |
| Frontend | Angular 20 |
| API Communication | REST |
| Real-Time Updates | Server-Sent Events (Optional) |
| Event Storage | SQLite |
| Snapshot Storage | Local File System |
| Logging | Python Logging |

---

# 17. Suggested POC Enhancements

The following additions significantly improve the client demonstration with minimal development effort:

1. Display confidence score above each detection.
2. Show live FPS.
3. Display camera connection status.
4. Display statistics:
   - Total Persons
   - Helmet Count
   - No Helmet Count
   - Total Violations
   - Last Violation Time
5. Snapshot gallery.
6. Configurable alert cooldown (5–10 seconds).
7. Burn timestamps onto evidence images.
8. Green bounding boxes for compliant detections.
9. Red bounding boxes for violations.
10. Save the original image and the annotated image separately.

---

# 18. Future Production Enhancements

The production version will extend this architecture with:

- Multiple CCTV streams
- Polygon-based Restricted Zones
- Multiple configurable zones
- ByteTrack-based person tracking
- Entry/Exit detection
- PPE Detection:
  - Helmet
  - Safety Vest
  - Gloves
  - Safety Shoes
- Configurable safety rules
- SMS, Email and WhatsApp notifications
- User authentication and authorization
- PostgreSQL database
- Docker deployment
- Kubernetes deployment
- Edge AI deployment
- Centralized monitoring
- Analytics dashboard
- Model version management
- Automatic retraining pipeline

---

# 19. Success Criteria

The POC will be considered successful if it demonstrates the following end-to-end workflow:

1. Prepare a custom helmet dataset in two phases (public dataset bootstrap, then domain-matched mobile recordings).
2. Fine-tune a pretrained YOLOv11 model.
3. Export the trained model.
4. Connect to a live mobile camera stream.
5. Detect people wearing helmets and people without helmets in real time.
6. Generate alerts only for helmet violations.
7. Capture evidence snapshots.
8. Record timestamps.
9. Store violation events.
10. Expose REST APIs.
11. Display live monitoring and event history through an Angular dashboard.

Successful completion of these objectives validates the complete AI lifecycle—from dataset preparation and model training to real-time inference and web application integration—and provides a solid foundation for developing a production-grade Helmet Compliance Detection System.
