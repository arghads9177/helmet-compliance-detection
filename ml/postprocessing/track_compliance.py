"""Per-track compliance monitor (spec §15, decisions §B.6 of
.claude/feature-specs/zone-settings-and-tracking.md).

`ComplianceStateMachine` (ml/postprocessing/compliance_state.py) asks one question per
frame -- "is >=1 no_helmet box visible" -- so two simultaneous violators produce a single
event. This module asks the same question per `track_id`, so each violating person gets
their own event and their own independent state. It is only meaningful once ByteTrack is
populating `Detection.track_id` (tracking.enabled: true, ml/inference/predictor.py::track);
detections with `track_id is None` are ignored here rather than folded into a shared
bucket. `compliance_state.py` is untouched -- it stays the presence-based fallback for
`tracking.enabled: false`.

`Event` here is a separate dataclass from `compliance_state.Event`, not a shared/extended
one: the two monitors are mutually exclusive at runtime (phase 5 picks one based on
`tracking.enabled`), and keeping them decoupled is what lets `compliance_state.py` stay a
zero-diff, zero-regression-risk file for this feature.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from ml.inference.predictor import Detection


class TrackState(Enum):
    COMPLIANT = "COMPLIANT"
    VIOLATION_ACTIVE = "VIOLATION_ACTIVE"


@dataclass
class Event:
    event_id: int
    track_id: int
    timestamp: datetime
    detections: list[Detection] = field(default_factory=list)


@dataclass
class _TrackRecord:
    state: TrackState = TrackState.COMPLIANT
    no_helmet_streak: int = 0
    clear_streak: int = 0
    last_event_time: datetime | None = None
    last_seen_frame: int = 0


class TrackComplianceMonitor:
    """One small state machine per `track_id`. `update()` is called once per processed
    frame with that frame's (zone-filtered) detections; a track absent from the list this
    frame simply isn't touched, and is evicted once it hasn't been seen for
    `track_ttl_frames` calls."""

    def __init__(
        self,
        violation_confirm_frames: int,
        violation_clear_frames: int,
        per_track_cooldown_seconds: float,
        track_ttl_frames: int,
    ) -> None:
        self.violation_confirm_frames = violation_confirm_frames
        self.violation_clear_frames = violation_clear_frames
        self.per_track_cooldown_seconds = per_track_cooldown_seconds
        self.track_ttl_frames = track_ttl_frames
        self._tracks: dict[int, _TrackRecord] = {}
        self._frame_count = 0
        self._event_count = 0

    def update(self, detections: list[Detection], timestamp: datetime) -> list[Event]:
        """Feeds one frame's detections. Returns zero, one, or several new Events -- one
        per track_id that crosses into VIOLATION_ACTIVE on this call."""
        self._frame_count += 1

        by_track: dict[int, list[Detection]] = {}
        for det in detections:
            if det.track_id is None:
                continue
            by_track.setdefault(det.track_id, []).append(det)

        events: list[Event] = []
        for track_id, track_detections in by_track.items():
            record = self._tracks.setdefault(track_id, _TrackRecord())
            record.last_seen_frame = self._frame_count
            no_helmet_detections = [d for d in track_detections if d.is_no_helmet]
            is_no_helmet = bool(no_helmet_detections)

            if record.state is TrackState.COMPLIANT:
                event = self._update_compliant(record, track_id, is_no_helmet, no_helmet_detections, timestamp)
                if event is not None:
                    events.append(event)
            else:
                self._update_violating(record, is_no_helmet)

        self._evict_stale_tracks()
        return events

    def _update_compliant(
        self,
        record: _TrackRecord,
        track_id: int,
        is_no_helmet: bool,
        no_helmet_detections: list[Detection],
        timestamp: datetime,
    ) -> Event | None:
        if not is_no_helmet:
            record.no_helmet_streak = 0
            return None

        record.no_helmet_streak += 1
        if record.no_helmet_streak < self.violation_confirm_frames:
            return None
        if self._within_cooldown(record, timestamp):
            return None
        return self._open_violation(record, track_id, no_helmet_detections, timestamp)

    def _update_violating(self, record: _TrackRecord, is_no_helmet: bool) -> None:
        if is_no_helmet:
            record.clear_streak = 0
            return
        record.clear_streak += 1
        if record.clear_streak >= self.violation_clear_frames:
            record.state = TrackState.COMPLIANT
            record.clear_streak = 0
            record.no_helmet_streak = 0

    def _within_cooldown(self, record: _TrackRecord, timestamp: datetime) -> bool:
        if record.last_event_time is None:
            return False
        return (timestamp - record.last_event_time).total_seconds() < self.per_track_cooldown_seconds

    def _open_violation(
        self, record: _TrackRecord, track_id: int, no_helmet_detections: list[Detection], timestamp: datetime
    ) -> Event:
        record.state = TrackState.VIOLATION_ACTIVE
        record.no_helmet_streak = 0
        record.clear_streak = 0
        record.last_event_time = timestamp
        self._event_count += 1
        return Event(event_id=self._event_count, track_id=track_id, timestamp=timestamp, detections=no_helmet_detections)

    def _evict_stale_tracks(self) -> None:
        stale = [
            track_id
            for track_id, record in self._tracks.items()
            if self._frame_count - record.last_seen_frame >= self.track_ttl_frames
        ]
        for track_id in stale:
            del self._tracks[track_id]

    def aggregate_state(self) -> str:
        """VIOLATION_ACTIVE if any track is currently in violation, else NO_VIOLATION --
        keeps LiveState.compliance_state a single string regardless of tracking mode."""
        any_violating = any(record.state is TrackState.VIOLATION_ACTIVE for record in self._tracks.values())
        return "VIOLATION_ACTIVE" if any_violating else "NO_VIOLATION"

    def active_track_ids(self) -> set[int]:
        """track_ids this monitor still holds state for (not yet evicted), so a caller can
        prune ZoneFilter's hysteresis state for tracks that have dropped out of both."""
        return set(self._tracks.keys())

    def reset(self) -> None:
        """Clears all per-track state -- called on a zone change so no track carries a
        streak or cooldown across the reset (mirrors Predictor.reset_tracker()). Does not
        reset the event-id counter: event_id must stay unique for the monitor's lifetime,
        the same way ComplianceStateMachine._event_count is never rewound."""
        self._tracks.clear()
