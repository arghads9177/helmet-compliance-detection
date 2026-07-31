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

## Installation & Usage

Full step-by-step guide (fresh clone through a live camera demo): `docs/deployment/local.md`.
Quick version:

```bash
uv sync                                              # Python env (repo root)
uv run python -m scripts.evaluation.promote_model --version v4 --status final   # model + OpenVINO export
cp api-services/config/.env.example api-services/config/.env
cd ui-services/angular && npm install && cd ../..
```

Run everything with one command:

```bash
deployment/local/start.sh   # api-services on :8000, ui-services/angular on :4200
deployment/local/stop.sh    # tears both down
```

Then open `http://localhost:4200`, use the gear icon on the Live Monitoring video panel
to connect a camera (e.g. a mobile IP-Webcam MJPEG URL), and watch violations land in
the Event Log. `GET http://localhost:8000/api/health` reports model load state and
version; interactive API docs at `/docs`.

Prefer containers? `docker compose -f docker/docker-compose.yml up -d --build` /
`docker compose -f docker/docker-compose.yml down`
starts and stops the same two services — a stretch goal (Docker/Kubernetes is out of
this POC's required scope per the PRD), but built, tested, and documented in
`docs/deployment/docker.md`.

## POC Deliverables Checklist

All six required deliverables exist — see `docs/implementation-plan.md` for the
phase-by-phase history behind each:

- [x] Trained model — `ml/models/best.pt` (+ `ml/models/best_openvino_model/`), promoted
      `v4`, `status: final`, clears every PRD §2 target
- [x] REST API — 8 endpoints (status/events/health/stream/camera connect-disconnect),
      run live against a real mobile camera for a full week
- [x] Angular dashboard — Live Monitoring + Event Log, live camera source control
- [x] Live camera demo — end to end, real IP-Webcam stream, real violation events with
      evidence snapshots
- [x] Documentation — this README, `docs/requirements/PRD.md`, `docs/architecture/TDD.md`,
      `docs/deployment/local.md`
- [x] Accuracy report — `docs/reports/testing_v4.md` (consolidated), metrics vs the PRD §2
      success criteria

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
