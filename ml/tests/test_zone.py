from dataclasses import dataclass

import numpy as np
import pytest

from ml.postprocessing.zone import Polygon, ZoneFilter, ZoneMode, validate_polygon

SQUARE = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]


@dataclass
class _Det:
    box: tuple[float, float, float, float]
    track_id: int | None = None


def _det_at(x: float, y: float, track_id: int | None = None, half: float = 2.0) -> _Det:
    """A tiny box centered on (x, y) in pixel space, so its centroid is (x, y)."""
    return _Det(box=(x - half, y - half, x + half, y + half), track_id=track_id)


# --- validate_polygon -------------------------------------------------------------

def test_valid_triangle_accepted():
    assert validate_polygon([(0.1, 0.1), (0.9, 0.1), (0.5, 0.9)]) == []


def test_valid_square_accepted():
    assert validate_polygon(SQUARE) == []


def test_fewer_than_three_points_rejected():
    errors = validate_polygon([(0.1, 0.1), (0.9, 0.1)])
    assert errors == ["Please select at least 3 points to create a valid polygon."]


def test_empty_points_rejected():
    errors = validate_polygon([])
    assert errors == ["Please select at least 3 points to create a valid polygon."]


def test_point_outside_frame_rejected():
    errors = validate_polygon([(0.1, 0.1), (1.5, 0.1), (0.5, 0.9)])
    assert errors == ["Polygon points must be inside the camera frame."]


def test_negative_coordinate_rejected():
    errors = validate_polygon([(-0.1, 0.1), (0.9, 0.1), (0.5, 0.9)])
    assert errors == ["Polygon points must be inside the camera frame."]


def test_boundary_coordinates_accepted():
    assert validate_polygon([(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)]) == []


def test_consecutive_duplicate_points_rejected():
    errors = validate_polygon([(0.1, 0.1), (0.10005, 0.10005), (0.9, 0.1), (0.5, 0.9)])
    assert errors == ["Remove duplicate consecutive points."]


def test_wraparound_duplicate_points_rejected():
    """Last point duplicating the first closes a degenerate edge too."""
    errors = validate_polygon([(0.1, 0.1), (0.9, 0.1), (0.5, 0.9), (0.1, 0.1)])
    assert errors == ["Remove duplicate consecutive points."]


def test_non_consecutive_repeated_point_not_flagged_as_duplicate():
    """A bowtie's repeated point isn't adjacent, so it's a self-intersection, not a
    consecutive-duplicate rejection."""
    bowtie = [(0.1, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.9)]
    errors = validate_polygon(bowtie)
    assert errors == ["Invalid polygon. Please select a non-self-intersecting zone."]


def test_self_intersecting_bowtie_rejected():
    bowtie = [(0.1, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.9)]
    errors = validate_polygon(bowtie)
    assert errors == ["Invalid polygon. Please select a non-self-intersecting zone."]


def test_convex_pentagon_not_flagged_self_intersecting():
    pentagon = [(0.5, 0.1), (0.9, 0.4), (0.75, 0.9), (0.25, 0.9), (0.1, 0.4)]
    assert validate_polygon(pentagon) == []


def test_degenerate_zero_area_polygon_rejected():
    """Three collinear points enclose no area."""
    errors = validate_polygon([(0.1, 0.1), (0.5, 0.1), (0.9, 0.1)])
    assert errors == ["The selected zone is too small."]


def test_tiny_polygon_below_area_threshold_rejected():
    tiny = [(0.5, 0.5), (0.501, 0.5), (0.501, 0.501), (0.5, 0.501)]
    errors = validate_polygon(tiny)
    assert errors == ["The selected zone is too small."]


# --- ZoneFilter.full_camera --------------------------------------------------------

def test_full_camera_returns_all_detections_unchanged():
    zone = ZoneFilter.full_camera()
    dets = [_det_at(10, 10), _det_at(9999, 9999)]  # second is absurd -- must not matter
    active, inactive = zone.split(dets, frame_shape=(1080, 1920, 3))
    assert active == dets
    assert inactive == []


def test_full_camera_evaluates_no_geometry():
    """pixel_points() would raise for a full_camera filter -- split() must never call it."""
    zone = ZoneFilter.full_camera()
    dets = [_det_at(10, 10)]
    zone.split(dets, frame_shape=(100, 100, 3))  # would raise if geometry were touched
    assert zone.mode is ZoneMode.FULL_CAMERA
    assert zone.polygon is None


def test_full_camera_mode_has_no_polygon():
    zone = ZoneFilter.full_camera()
    with pytest.raises(ValueError):
        zone.pixel_points((100, 100, 3))


# --- ZoneFilter membership: inside / outside / boundary ---------------------------

def test_polygon_requires_a_polygon_argument():
    with pytest.raises(ValueError):
        ZoneFilter(mode=ZoneMode.POLYGON)


def test_point_well_inside_polygon_is_active():
    zone = ZoneFilter.from_polygon(Polygon(name="z", points=SQUARE), margin_px=12)
    det = _det_at(500, 500)  # center of a 1000x1000 frame's [250,750]^2 square
    active, inactive = zone.split([det], frame_shape=(1000, 1000, 3))
    assert active == [det]
    assert inactive == []


def test_point_well_outside_polygon_is_inactive():
    zone = ZoneFilter.from_polygon(Polygon(name="z", points=SQUARE), margin_px=12)
    det = _det_at(10, 10)
    active, inactive = zone.split([det], frame_shape=(1000, 1000, 3))
    assert active == []
    assert inactive == [det]


def test_boundary_point_within_margin_is_active():
    """5px outside the [250,750]^2 square, well within the 12px margin."""
    zone = ZoneFilter.from_polygon(Polygon(name="z", points=SQUARE), margin_px=12)
    det = _det_at(245, 500)
    active, _ = zone.split([det], frame_shape=(1000, 1000, 3))
    assert active == [det]


def test_boundary_point_beyond_margin_is_inactive():
    """20px outside the square, beyond the 12px margin."""
    zone = ZoneFilter.from_polygon(Polygon(name="z", points=SQUARE), margin_px=12)
    det = _det_at(230, 500)
    _, inactive = zone.split([det], frame_shape=(1000, 1000, 3))
    assert inactive == [det]


def test_zero_margin_excludes_point_just_outside():
    zone = ZoneFilter.from_polygon(Polygon(name="z", points=SQUARE), margin_px=0)
    det = _det_at(245, 500)
    _, inactive = zone.split([det], frame_shape=(1000, 1000, 3))
    assert inactive == [det]


def test_multiple_detections_split_independently():
    zone = ZoneFilter.from_polygon(Polygon(name="z", points=SQUARE), margin_px=12)
    inside = _det_at(500, 500, track_id=1)
    outside = _det_at(10, 10, track_id=2)
    active, inactive = zone.split([inside, outside], frame_shape=(1000, 1000, 3))
    assert active == [inside]
    assert inactive == [outside]


# --- ZoneFilter hysteresis ----------------------------------------------------------

def test_track_seeded_by_raw_test_on_first_frame():
    """No delay for a track that first appears already inside the zone."""
    zone = ZoneFilter.from_polygon(
        Polygon(name="z", points=SQUARE), margin_px=12, enter_frames=3, exit_frames=5
    )
    det = _det_at(500, 500, track_id=1)
    active, _ = zone.split([det], frame_shape=(1000, 1000, 3))
    assert active == [det]


def test_flickering_boundary_does_not_flip_membership():
    """A track alternating in/out frame-to-frame must never accumulate enough
    consecutive opposite readings to cross the enter/exit threshold."""
    zone = ZoneFilter.from_polygon(
        Polygon(name="z", points=SQUARE), margin_px=0, enter_frames=3, exit_frames=3
    )
    outside_det = _det_at(230, 500, track_id=7)  # settles OUTSIDE on frame 1
    inside_det = _det_at(500, 500, track_id=7)  # raw-inside, alternated in

    _, inactive = zone.split([outside_det], frame_shape=(1000, 1000, 3))
    assert inactive == [outside_det]

    for _ in range(10):
        active, inactive = zone.split([inside_det], frame_shape=(1000, 1000, 3))
        assert inactive == [inside_det]  # still settled OUTSIDE, opposite_count reset
        assert active == []
        active, inactive = zone.split([outside_det], frame_shape=(1000, 1000, 3))
        assert inactive == [outside_det]


def test_sustained_entry_flips_to_active_after_enter_frames():
    zone = ZoneFilter.from_polygon(
        Polygon(name="z", points=SQUARE), margin_px=0, enter_frames=3, exit_frames=5
    )
    outside_det = _det_at(10, 10, track_id=1)
    zone.split([outside_det], frame_shape=(1000, 1000, 3))  # seed OUTSIDE

    inside_det = _det_at(500, 500, track_id=1)
    for i in range(3):
        active, inactive = zone.split([inside_det], frame_shape=(1000, 1000, 3))
        if i < 2:  # frames 1-2 of 3: not enough consecutive frames yet
            assert inactive == [inside_det]
            assert active == []
        else:  # 3rd consecutive raw-inside frame: flips
            assert active == [inside_det]
            assert inactive == []


def test_sustained_exit_flips_to_inactive_after_exit_frames():
    zone = ZoneFilter.from_polygon(
        Polygon(name="z", points=SQUARE), margin_px=0, enter_frames=3, exit_frames=2
    )
    inside_det = _det_at(500, 500, track_id=1)
    zone.split([inside_det], frame_shape=(1000, 1000, 3))  # seed INSIDE

    outside_det = _det_at(10, 10, track_id=1)
    first = zone.split([outside_det], frame_shape=(1000, 1000, 3))
    assert first[0] == [outside_det]  # 1 of 2: still settled INSIDE -> reported active

    second = zone.split([outside_det], frame_shape=(1000, 1000, 3))
    assert second[1] == [outside_det]  # 2 of 2: flips to OUTSIDE


def test_forget_prunes_hysteresis_state_for_dropped_tracks():
    zone = ZoneFilter.from_polygon(
        Polygon(name="z", points=SQUARE), margin_px=0, enter_frames=3, exit_frames=3
    )
    inside_det = _det_at(500, 500, track_id=1)
    zone.split([inside_det], frame_shape=(1000, 1000, 3))
    assert 1 in zone._track_state

    zone.forget([1])
    assert 1 not in zone._track_state

    # After forgetting, the same track_id is reseeded fresh by the raw test.
    outside_det = _det_at(10, 10, track_id=1)
    _, inactive = zone.split([outside_det], frame_shape=(1000, 1000, 3))
    assert inactive == [outside_det]


def test_untracked_detection_uses_raw_test_with_no_hysteresis():
    zone = ZoneFilter.from_polygon(
        Polygon(name="z", points=SQUARE), margin_px=0, enter_frames=3, exit_frames=3
    )
    outside_det = _det_at(10, 10, track_id=None)
    inside_det = _det_at(500, 500, track_id=None)

    _, inactive = zone.split([outside_det], frame_shape=(1000, 1000, 3))
    assert inactive == [outside_det]

    active, _ = zone.split([inside_det], frame_shape=(1000, 1000, 3))
    assert active == [inside_det]  # no track identity to hold hysteresis state, so raw wins immediately


# --- normalized -> pixel mapping ---------------------------------------------------

def test_pixel_points_maps_normalized_to_pixels_at_hd_resolution():
    zone = ZoneFilter.from_polygon(Polygon(name="z", points=SQUARE))
    px = zone.pixel_points((1080, 1920, 3))
    expected = np.array([[480.0, 270.0], [1440.0, 270.0], [1440.0, 810.0], [480.0, 810.0]], dtype=np.float32)
    np.testing.assert_allclose(px, expected)


def test_pixel_points_maps_normalized_to_pixels_at_different_resolution():
    zone = ZoneFilter.from_polygon(Polygon(name="z", points=SQUARE))
    px = zone.pixel_points((720, 1280, 3))
    expected = np.array([[320.0, 180.0], [960.0, 180.0], [960.0, 540.0], [320.0, 540.0]], dtype=np.float32)
    np.testing.assert_allclose(px, expected)


def test_pixel_points_recomputed_per_call_not_cached():
    zone = ZoneFilter.from_polygon(Polygon(name="z", points=SQUARE))
    small = zone.pixel_points((100, 100, 3))
    large = zone.pixel_points((1000, 1000, 3))
    np.testing.assert_allclose(large, small * 10)
