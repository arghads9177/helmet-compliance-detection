# helmet-compliance-detection

Industrial facilities require workers entering restricted or hazardous areas to wear safety
helmets. Manual monitoring is inefficient and prone to human error. This POC automatically
detects workers entering the camera view without wearing a safety helmet and immediately
generates an alert with supporting evidence. Unlike the production system, this POC focuses
on demonstrating the complete AI workflow from dataset preparation to real-time inference.

**CV task:** object detection (YOLOv11n, fine-tuned) — each detected person classified
directly as `helmet` or `no_helmet`, no separate person/helmet association step.

See `docs/requirements/PRD.md` and `docs/architecture/TDD.md` for the full problem
definition and design, and `docs/implementation-plan.md` for the phase-by-phase build plan.

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Detection model | YOLOv11n (Ultralytics, fine-tuned) |
| Training | Google Colab, T4 GPU (self-contained notebook) |
| Annotation | CVAT |
| Backend | FastAPI, SQLite, OpenCV |
| Frontend | Angular 20 |
| Env/dependency management | `uv` |

## Known Limitations (POC Scope)

Single camera stream only, no person tracking, no PPE detection beyond helmets, no user
authentication, no polygon/multi-zone support, no SMS/Email/WhatsApp notifications, no
Docker/Kubernetes deployment, day/adequately-lit conditions only. Duplicate-alert suppression
is presence-based rather than per-person (tracking is out of scope), so two simultaneous
violators register as a single event — an accepted trade-off for this POC.

Full in/out-of-scope table: `docs/requirements/PRD.md` § 8.

## Future Production Enhancements

Out of scope for this POC but planned for the production system: multiple CCTV streams,
polygon-based restricted zones, ByteTrack-based person tracking, entry/exit detection,
broader PPE detection (vest, gloves, shoes), configurable safety rules, real notification
channels, authentication, PostgreSQL, Docker/Kubernetes, edge deployment, an automatic
retraining pipeline. Full list: `docs/helmet-compliance-poc-spec.md` § 18.
