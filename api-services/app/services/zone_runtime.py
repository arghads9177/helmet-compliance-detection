"""Lock-guarded holder for the currently active zone configuration (§B.7 of
.claude/feature-specs/zone-settings-and-tracking.md). PUT /api/settings/zone runs on the
HTTP thread; the tracker and compliance state it must eventually reset live on the
worker thread. Mutating them directly from the HTTP handler would race the worker
mid-inference, so this object only swaps in a new ZoneFilter and raises a flag -- the
worker (wired up in a later phase) is the one that calls take_reset() and actually
resets its own tracker/compliance objects, on its own thread, at the top of a frame.

Also the single place mode/zone name is read for the status payload, so the UI and the
inference pipeline can never disagree about what's currently active.
"""
from __future__ import annotations

import threading

from ml.postprocessing.zone import Polygon, ZoneFilter, ZoneMode


class ZoneRuntime:
    def __init__(
        self,
        mode: ZoneMode,
        polygon: Polygon | None,
        margin_px: float,
        enter_frames: int,
        exit_frames: int,
    ) -> None:
        self._margin_px = margin_px
        self._enter_frames = enter_frames
        self._exit_frames = exit_frames
        self._lock = threading.Lock()
        self._mode = mode
        self._polygon = polygon if mode is ZoneMode.POLYGON else None
        self._filter = self._build_filter()
        self._reset_pending = False

    def _build_filter(self) -> ZoneFilter:
        if self._mode is ZoneMode.POLYGON and self._polygon is not None:
            return ZoneFilter.from_polygon(
                self._polygon,
                margin_px=self._margin_px,
                enter_frames=self._enter_frames,
                exit_frames=self._exit_frames,
            )
        return ZoneFilter.full_camera()

    def apply(self, mode: ZoneMode, polygon: Polygon | None) -> None:
        """Swaps in a new ZoneFilter and raises the reset flag. Called from the HTTP
        thread on a successful save; the worker thread picks up both under lock, at the
        top of its next frame."""
        with self._lock:
            self._mode = mode
            self._polygon = polygon if mode is ZoneMode.POLYGON else None
            self._filter = self._build_filter()
            self._reset_pending = True

    def current(self) -> ZoneFilter:
        with self._lock:
            return self._filter

    def take_reset(self) -> bool:
        """Test-and-clear: True at most once per apply()."""
        with self._lock:
            pending, self._reset_pending = self._reset_pending, False
            return pending

    def describe(self) -> tuple[str, str | None]:
        """(zone_mode, zone_name) for the status payload."""
        with self._lock:
            return self._mode.value, (self._polygon.name if self._polygon else None)
