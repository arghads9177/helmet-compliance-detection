"""FR-4/5/6 alert state machine (spec §13): one event per continuous violation, no
duplicates while it stays visible, reset only after a grace period.

Presence-based, not per-person, because person tracking is out of scope (spec §3): the
machine only asks "is >=1 no_helmet box visible in this frame", not "which person". Two
simultaneously non-compliant people therefore produce one event, not two -- an accepted
POC trade-off (see docs/architecture/TDD.md §12 risks table), not a bug.

Without a grace period a single dropped-detection frame mid-violation would flip the
state back to NO_VIOLATION and let the very next frame emit a duplicate event for the
same continuous violation, defeating FR-5. `grace_frames` consecutive clear frames are
required before the reset takes effect. `cooldown_seconds` is a second, independent floor
on event spacing (spec §17 enhancement #6), covering the case where a violation clears,
grace-resets, and a new violation starts again within a couple of seconds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from ml.inference.predictor import Detection


class ComplianceState(Enum):
    NO_VIOLATION = "NO_VIOLATION"
    VIOLATION_ACTIVE = "VIOLATION_ACTIVE"


@dataclass
class Event:
    event_id: int
    timestamp: datetime
    detections: list[Detection] = field(default_factory=list)


class ComplianceStateMachine:
    def __init__(self, grace_frames: int, cooldown_seconds: float) -> None:
        self.grace_frames = grace_frames
        self.cooldown_seconds = cooldown_seconds
        self.state = ComplianceState.NO_VIOLATION
        self._clear_frame_count = 0
        self._last_event_time: datetime | None = None
        self._event_count = 0

    def update(self, detections: list[Detection], timestamp: datetime) -> Event | None:
        """Feed one frame's detections. Returns a new Event exactly on the frame that
        opens a violation; None on every other frame (already active, still clear,
        or within grace/cooldown)."""
        no_helmet_detections = [d for d in detections if d.is_no_helmet]
        violation_present = bool(no_helmet_detections)

        if self.state is ComplianceState.NO_VIOLATION:
            if not violation_present:
                return None
            if self._within_cooldown(timestamp):
                return None
            return self._open_violation(no_helmet_detections, timestamp)

        # VIOLATION_ACTIVE
        if violation_present:
            self._clear_frame_count = 0
            return None

        self._clear_frame_count += 1
        if self._clear_frame_count >= self.grace_frames:
            self.state = ComplianceState.NO_VIOLATION
            self._clear_frame_count = 0
        return None

    def _within_cooldown(self, timestamp: datetime) -> bool:
        if self._last_event_time is None:
            return False
        return (timestamp - self._last_event_time).total_seconds() < self.cooldown_seconds

    def _open_violation(self, no_helmet_detections: list[Detection], timestamp: datetime) -> Event:
        self.state = ComplianceState.VIOLATION_ACTIVE
        self._clear_frame_count = 0
        self._last_event_time = timestamp
        self._event_count += 1
        return Event(event_id=self._event_count, timestamp=timestamp, detections=no_helmet_detections)
