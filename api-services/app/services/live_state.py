"""Spec Gap #2: the single shared, lock-guarded state object the background inference
worker writes to and every route reads from. Routes never touch the camera or model
directly -- this is the only thing they read -- which keeps the request path fast and
gives one authoritative place for the camera-disconnect flag Phase 7's stress tests use.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class LiveState:
    camera_connected: bool = False
    camera_url: str | None = None
    fps: float = 0.0
    compliance_state: str = "NO_VIOLATION"
    person_count: int = 0
    helmet_count: int = 0
    no_helmet_count: int = 0
    total_violations: int = 0
    last_violation_time: datetime | None = None
    latest_annotated_jpeg: bytes | None = None
    model_version: str = "unknown"
    frame_width: int = 0
    frame_height: int = 0
    zone_mode: str = "full_camera"
    zone_name: str | None = None
    persons_outside_zone: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "camera_connected": self.camera_connected,
                "camera_url": self.camera_url,
                "fps": self.fps,
                "compliance_state": self.compliance_state,
                "person_count": self.person_count,
                "helmet_count": self.helmet_count,
                "no_helmet_count": self.no_helmet_count,
                "total_violations": self.total_violations,
                "last_violation_time": self.last_violation_time,
                "model_version": self.model_version,
                "frame_width": self.frame_width,
                "frame_height": self.frame_height,
                "zone_mode": self.zone_mode,
                "zone_name": self.zone_name,
                "persons_outside_zone": self.persons_outside_zone,
            }

    def latest_frame(self) -> bytes | None:
        with self._lock:
            return self.latest_annotated_jpeg

    def update_frame(
        self,
        annotated_jpeg: bytes,
        person_count: int,
        helmet_count: int,
        no_helmet_count: int,
        compliance_state: str,
        fps: float,
        frame_width: int = 0,
        frame_height: int = 0,
        zone_mode: str = "full_camera",
        zone_name: str | None = None,
        persons_outside_zone: int = 0,
    ) -> None:
        with self._lock:
            self.latest_annotated_jpeg = annotated_jpeg
            self.person_count = person_count
            self.helmet_count = helmet_count
            self.no_helmet_count = no_helmet_count
            self.compliance_state = compliance_state
            self.fps = fps
            self.camera_connected = True
            self.frame_width = frame_width
            self.frame_height = frame_height
            self.zone_mode = zone_mode
            self.zone_name = zone_name
            self.persons_outside_zone = persons_outside_zone

    def record_violation(self, timestamp: datetime) -> None:
        with self._lock:
            self.total_violations += 1
            self.last_violation_time = timestamp

    def set_disconnected(self) -> None:
        with self._lock:
            self.camera_connected = False

    def set_camera_url(self, camera_url: str | None) -> None:
        """Called by CameraManager on connect (new URL, before we know if it succeeds)
        and disconnect (None). Resets camera_connected in the same lock acquisition so a
        stale True from a previous connection is never misread as "already connected"
        for the new target."""
        with self._lock:
            self.camera_url = camera_url
            self.camera_connected = False
