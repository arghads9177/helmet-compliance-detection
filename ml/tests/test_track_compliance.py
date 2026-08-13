from datetime import datetime, timedelta

from ml.inference.predictor import Detection
from ml.postprocessing.track_compliance import TrackComplianceMonitor

T0 = datetime(2026, 7, 24, 14, 10, 0)


def _det(class_name, track_id, conf=0.9):
    return Detection(
        box=(0, 0, 10, 10),
        class_id=1 if class_name == "no_helmet" else 0,
        class_name=class_name,
        confidence=conf,
        track_id=track_id,
    )


def _t(seconds):
    return T0 + timedelta(seconds=seconds)


def _monitor(confirm=3, clear=15, cooldown=7, ttl=60):
    return TrackComplianceMonitor(
        violation_confirm_frames=confirm,
        violation_clear_frames=clear,
        per_track_cooldown_seconds=cooldown,
        track_ttl_frames=ttl,
    )


def test_helmet_only_never_emits():
    monitor = _monitor(confirm=3)
    for i in range(10):
        events = monitor.update([_det("helmet", track_id=1)], _t(i))
        assert events == []
    assert monitor.aggregate_state() == "NO_VIOLATION"


def test_detections_without_track_id_are_ignored():
    monitor = _monitor(confirm=3)
    for i in range(10):
        events = monitor.update([_det("no_helmet", track_id=None)], _t(i))
        assert events == []
    assert monitor.aggregate_state() == "NO_VIOLATION"


def test_no_event_until_confirm_frames_reached():
    monitor = _monitor(confirm=3)
    for i in range(2):
        events = monitor.update([_det("no_helmet", track_id=1)], _t(i))
        assert events == []
    assert monitor.aggregate_state() == "NO_VIOLATION"


def test_confirm_th_frame_emits_exactly_one_event():
    monitor = _monitor(confirm=3)
    monitor.update([_det("no_helmet", track_id=1)], _t(0))
    monitor.update([_det("no_helmet", track_id=1)], _t(1))
    events = monitor.update([_det("no_helmet", track_id=1)], _t(2))

    assert len(events) == 1
    assert events[0].track_id == 1
    assert events[0].event_id == 1
    assert monitor.aggregate_state() == "VIOLATION_ACTIVE"


def test_single_misclassified_frame_mid_compliance_does_not_emit():
    monitor = _monitor(confirm=3)
    monitor.update([_det("no_helmet", track_id=1)], _t(0))  # streak=1
    monitor.update([_det("helmet", track_id=1)], _t(1))  # streak resets to 0
    events = monitor.update([_det("no_helmet", track_id=1)], _t(2))  # streak=1 again

    assert events == []
    assert monitor.aggregate_state() == "NO_VIOLATION"


def test_helmet_removal_on_stable_track_id_emits_event():
    monitor = _monitor(confirm=3)
    monitor.update([_det("helmet", track_id=1)], _t(0))
    monitor.update([_det("helmet", track_id=1)], _t(1))
    monitor.update([_det("no_helmet", track_id=1)], _t(2))
    monitor.update([_det("no_helmet", track_id=1)], _t(3))
    events = monitor.update([_det("no_helmet", track_id=1)], _t(4))

    assert len(events) == 1
    assert events[0].track_id == 1


def test_no_duplicate_while_violation_stays_active():
    monitor = _monitor(confirm=3, cooldown=0)
    for i in range(3):
        monitor.update([_det("no_helmet", track_id=1)], _t(i))

    for i in range(3, 50):
        events = monitor.update([_det("no_helmet", track_id=1)], _t(i))
        assert events == []
    assert monitor.aggregate_state() == "VIOLATION_ACTIVE"


def test_recovery_then_fresh_violation_emits_second_event():
    monitor = _monitor(confirm=2, clear=2, cooldown=0)
    first = monitor.update([_det("no_helmet", track_id=1)], _t(0))
    first += monitor.update([_det("no_helmet", track_id=1)], _t(1))
    assert len(first) == 1
    assert first[0].event_id == 1

    monitor.update([_det("helmet", track_id=1)], _t(2))
    monitor.update([_det("helmet", track_id=1)], _t(3))
    assert monitor.aggregate_state() == "NO_VIOLATION"

    monitor.update([_det("no_helmet", track_id=1)], _t(4))
    second = monitor.update([_det("no_helmet", track_id=1)], _t(5))

    assert len(second) == 1
    assert second[0].event_id == 2


def test_two_simultaneous_violators_emit_two_events_with_distinct_track_ids():
    monitor = _monitor(confirm=2, cooldown=0)
    monitor.update([_det("no_helmet", track_id=1), _det("no_helmet", track_id=2)], _t(0))
    events = monitor.update([_det("no_helmet", track_id=1), _det("no_helmet", track_id=2)], _t(1))

    assert len(events) == 2
    assert {e.track_id for e in events} == {1, 2}
    assert events[0].event_id != events[1].event_id


def test_per_track_cooldown_suppresses_a_fast_re_violation():
    monitor = _monitor(confirm=1, clear=1, cooldown=5)
    first = monitor.update([_det("no_helmet", track_id=1)], _t(0))
    assert len(first) == 1

    monitor.update([_det("helmet", track_id=1)], _t(1))  # clears back to COMPLIANT

    within_cooldown = monitor.update([_det("no_helmet", track_id=1)], _t(2))
    assert within_cooldown == []

    after_cooldown = monitor.update([_det("no_helmet", track_id=1)], _t(10))
    assert len(after_cooldown) == 1
    assert after_cooldown[0].event_id == 2


def test_track_state_evicted_after_ttl_frames():
    monitor = _monitor(confirm=3, ttl=5)
    monitor.update([_det("no_helmet", track_id=1)], _t(0))
    assert monitor.active_track_ids() == {1}

    for i in range(1, 6):
        monitor.update([], _t(i))  # track_id 1 absent every frame

    assert monitor.active_track_ids() == set()


def test_reset_clears_track_state_but_not_event_ids():
    monitor = _monitor(confirm=1, cooldown=0)
    first = monitor.update([_det("no_helmet", track_id=1)], _t(0))
    assert len(first) == 1
    assert monitor.active_track_ids() == {1}

    monitor.reset()
    assert monitor.active_track_ids() == set()
    assert monitor.aggregate_state() == "NO_VIOLATION"

    second = monitor.update([_det("no_helmet", track_id=1)], _t(1))
    assert len(second) == 1
    assert second[0].event_id == 2  # counter keeps incrementing, not rewound


def test_event_carries_only_no_helmet_detections_for_that_track():
    monitor = _monitor(confirm=1, cooldown=0)
    events = monitor.update([_det("helmet", track_id=1), _det("no_helmet", track_id=2)], _t(0))

    assert len(events) == 1
    assert events[0].track_id == 2
    assert len(events[0].detections) == 1
    assert events[0].detections[0].class_name == "no_helmet"
