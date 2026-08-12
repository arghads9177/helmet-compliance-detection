"""Zone geometry for Full Camera View / Polygon Zone Selection (spec §13/§14 of
docs/Claude Code Prompt — Add Zone Settings...md, decisions §B.3/§B.4 of
.claude/feature-specs/zone-settings-and-tracking.md).

Pure geometry, no I/O: this module never reads config, the settings file, or a camera
frame -- it only knows normalized polygon points and pixel boxes. It deliberately does
not import `ml.inference.predictor.Detection` so it stays decoupled from the tracking
work landing in a later phase; `split()` accepts anything with a `.box` attribute
(absolute-pixel xyxy) and an optional `.track_id` attribute, and returns the same type
it was given.

The model detects heads, not people (no `person` class), so the representative point
for zone membership is the head-box **centroid**, not a ground-plane foot point -- a
polygon here is an image-space region of interest, not a floor area.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Protocol, TypeVar

import cv2
import numpy as np

DUPLICATE_POINT_TOLERANCE = 1e-4
MIN_POLYGON_AREA_FRACTION = 0.005  # fraction of the (normalized, unit-square) frame


class _HasBox(Protocol):
    box: tuple[float, float, float, float]


T = TypeVar("T", bound=_HasBox)  # detection-like: has `.box`; may have `.track_id`


class ZoneMode(Enum):
    FULL_CAMERA = "full_camera"
    POLYGON = "polygon"


@dataclass
class Polygon:
    name: str
    points: list[tuple[float, float]]  # normalized [0, 1], relative to the camera frame


def validate_polygon(points: list[tuple[float, float]]) -> list[str]:
    """Returns human-readable validation errors, or [] if the polygon is acceptable.
    Checks are ordered cheapest/most-fundamental first and stop at the first failing
    category -- a polygon with too few points has nothing meaningful to say about
    self-intersection, so piling on unrelated messages would only confuse the operator.
    """
    if len(points) < 3:
        return ["Please select at least 3 points to create a valid polygon."]

    if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in points):
        return ["Polygon points must be inside the camera frame."]

    if _has_consecutive_duplicates(points):
        return ["Remove duplicate consecutive points."]

    if _is_self_intersecting(points):
        return ["Invalid polygon. Please select a non-self-intersecting zone."]

    if _shoelace_area(points) < MIN_POLYGON_AREA_FRACTION:
        return ["The selected zone is too small."]

    return []


def _has_consecutive_duplicates(points: list[tuple[float, float]]) -> bool:
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        if abs(x1 - x2) < DUPLICATE_POINT_TOLERANCE and abs(y1 - y2) < DUPLICATE_POINT_TOLERANCE:
            return True
    return False


def _shoelace_area(points: list[tuple[float, float]]) -> float:
    n = len(points)
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _is_self_intersecting(points: list[tuple[float, float]]) -> bool:
    """Pairwise non-adjacent segment intersection. O(n^2), but polygons here top out
    around a dozen operator-clicked points, so the naive check is free."""
    n = len(points)
    edges = [(points[i], points[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if j == (i + 1) % n or i == (j + 1) % n:
                continue  # adjacent edges share a vertex by construction, not a crossing
            if _segments_intersect(*edges[i], *edges[j]):
                return True
    return False


def _orientation(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> int:
    val = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    if abs(val) < 1e-12:
        return 0
    return 1 if val > 0 else 2


def _on_segment(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> bool:
    return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])


def _segments_intersect(
    p1: tuple[float, float], q1: tuple[float, float], p2: tuple[float, float], q2: tuple[float, float]
) -> bool:
    o1, o2 = _orientation(p1, q1, p2), _orientation(p1, q1, q2)
    o3, o4 = _orientation(p2, q2, p1), _orientation(p2, q2, q1)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and _on_segment(p1, p2, q1):
        return True
    if o2 == 0 and _on_segment(p1, q2, q1):
        return True
    if o3 == 0 and _on_segment(p2, p1, q2):
        return True
    if o4 == 0 and _on_segment(p2, q1, q2):
        return True

    return False


def _centroid(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass
class _TrackZoneState:
    inside: bool
    opposite_count: int = 0


class ZoneFilter:
    """Splits detections into (active, inactive) against either the full frame or a
    polygon zone. Polygon membership uses per-track hysteresis (§B.4) so a box jittering
    across the boundary doesn't flip membership every frame; a track's first-seen frame
    is seeded by the raw test so entry isn't delayed for someone walking straight in.
    """

    def __init__(
        self,
        mode: ZoneMode,
        polygon: Polygon | None = None,
        margin_px: float = 12.0,
        enter_frames: int = 3,
        exit_frames: int = 5,
    ) -> None:
        if mode is ZoneMode.POLYGON and polygon is None:
            raise ValueError("ZoneMode.POLYGON requires a polygon")
        self.mode = mode
        self.polygon = polygon
        self.margin_px = margin_px
        self.enter_frames = enter_frames
        self.exit_frames = exit_frames
        self._track_state: dict[int, _TrackZoneState] = {}

    @classmethod
    def full_camera(cls) -> "ZoneFilter":
        return cls(mode=ZoneMode.FULL_CAMERA)

    @classmethod
    def from_polygon(
        cls, polygon: Polygon, margin_px: float = 12.0, enter_frames: int = 3, exit_frames: int = 5
    ) -> "ZoneFilter":
        return cls(
            mode=ZoneMode.POLYGON,
            polygon=polygon,
            margin_px=margin_px,
            enter_frames=enter_frames,
            exit_frames=exit_frames,
        )

    def split(self, detections: list[T], frame_shape: tuple[int, ...]) -> tuple[list[T], list[T]]:
        if self.mode is ZoneMode.FULL_CAMERA:
            return list(detections), []  # backward-compat guarantee: no geometry evaluated

        polygon_px = self.pixel_points(frame_shape)
        active: list[T] = []
        inactive: list[T] = []
        for det in detections:
            point = _centroid(det.box)
            raw_inside = self._raw_membership(point, polygon_px)
            track_id = getattr(det, "track_id", None)
            is_active = raw_inside if track_id is None else self._settle(track_id, raw_inside)
            (active if is_active else inactive).append(det)
        return active, inactive

    def _raw_membership(self, point: tuple[float, float], polygon_px: np.ndarray) -> bool:
        distance = cv2.pointPolygonTest(polygon_px, point, True)
        return distance >= -self.margin_px

    def _settle(self, track_id: int, raw_inside: bool) -> bool:
        state = self._track_state.get(track_id)
        if state is None:
            self._track_state[track_id] = _TrackZoneState(inside=raw_inside)
            return raw_inside

        if raw_inside == state.inside:
            state.opposite_count = 0
            return state.inside

        state.opposite_count += 1
        threshold = self.enter_frames if not state.inside else self.exit_frames
        if state.opposite_count >= threshold:
            state.inside = raw_inside
            state.opposite_count = 0
        return state.inside

    def forget(self, track_ids: Iterable[int]) -> None:
        """Prunes hysteresis state for tracks the tracker has dropped, so a reused
        track_id after eviction doesn't inherit stale membership."""
        for track_id in track_ids:
            self._track_state.pop(track_id, None)

    def pixel_points(self, frame_shape: tuple[int, ...]) -> np.ndarray:
        """Normalized polygon points resolved to pixel coordinates against the current
        frame's shape, recomputed every call so a mid-run resolution change (camera
        reconnect) degrades gracefully instead of misaligning against a stale size."""
        if self.polygon is None:
            raise ValueError("pixel_points() requires a polygon zone; this filter is full_camera")
        frame_height, frame_width = frame_shape[0], frame_shape[1]
        points = [(x * frame_width, y * frame_height) for x, y in self.polygon.points]
        return np.array(points, dtype=np.float32)
