from datetime import datetime, timedelta

from ml.inference.predictor import Detection
from ml.postprocessing.compliance_state import ComplianceState, ComplianceStateMachine

T0 = datetime(2026, 7, 24, 14, 10, 0)


def _det(class_name, conf=0.9):
    return Detection(box=(0, 0, 10, 10), class_id=1 if class_name == "no_helmet" else 0,
                      class_name=class_name, confidence=conf)


def _t(seconds):
    return T0 + timedelta(seconds=seconds)


def test_no_detections_stays_no_violation():
    machine = ComplianceStateMachine(grace_frames=15, cooldown_seconds=5)
    event = machine.update([], _t(0))
    assert event is None
    assert machine.state is ComplianceState.NO_VIOLATION


def test_no_helmet_appearing_emits_single_event():
    machine = ComplianceStateMachine(grace_frames=15, cooldown_seconds=5)
    event = machine.update([_det("no_helmet")], _t(0))
    assert event is not None
    assert event.event_id == 1
    assert machine.state is ComplianceState.VIOLATION_ACTIVE


def test_no_helmet_staying_visible_does_not_duplicate():
    """Mirrors the FR-5 example table: frame 20 opens the event, frames 21-300 (same
    person still visible) must be ignored."""
    machine = ComplianceStateMachine(grace_frames=15, cooldown_seconds=5)
    first = machine.update([_det("no_helmet")], _t(0))
    assert first is not None

    for i in range(1, 280):
        event = machine.update([_det("no_helmet")], _t(i * 0.05))
        assert event is None


def test_single_dropped_frame_does_not_reset_or_duplicate():
    """The key robustness fix: one clear frame mid-violation must not flip the state
    back to NO_VIOLATION and must not emit a second event."""
    machine = ComplianceStateMachine(grace_frames=15, cooldown_seconds=5)
    machine.update([_det("no_helmet")], _t(0))

    event = machine.update([], _t(1))  # one dropped-detection frame
    assert event is None
    assert machine.state is ComplianceState.VIOLATION_ACTIVE

    event = machine.update([_det("no_helmet")], _t(2))  # detection resumes
    assert event is None
    assert machine.state is ComplianceState.VIOLATION_ACTIVE


def test_grace_period_holds_state_until_n_consecutive_clear_frames():
    machine = ComplianceStateMachine(grace_frames=3, cooldown_seconds=0)
    machine.update([_det("no_helmet")], _t(0))

    for i in range(1, 3):
        machine.update([], _t(i))
        assert machine.state is ComplianceState.VIOLATION_ACTIVE

    machine.update([], _t(3))
    assert machine.state is ComplianceState.NO_VIOLATION


def test_reset_then_new_violation_generates_new_event():
    machine = ComplianceStateMachine(grace_frames=2, cooldown_seconds=0)
    first = machine.update([_det("no_helmet")], _t(0))
    assert first.event_id == 1

    for i in range(1, 3):
        machine.update([], _t(i))
    assert machine.state is ComplianceState.NO_VIOLATION

    second = machine.update([_det("no_helmet")], _t(10))
    assert second is not None
    assert second.event_id == 2


def test_cooldown_suppresses_a_new_violation_right_after_reset():
    machine = ComplianceStateMachine(grace_frames=1, cooldown_seconds=5)
    first = machine.update([_det("no_helmet")], _t(0))
    assert first is not None

    machine.update([], _t(1))  # grace_frames=1 clear frame resets to NO_VIOLATION
    assert machine.state is ComplianceState.NO_VIOLATION

    within_cooldown = machine.update([_det("no_helmet")], _t(2))
    assert within_cooldown is None
    assert machine.state is ComplianceState.NO_VIOLATION

    after_cooldown = machine.update([_det("no_helmet")], _t(10))
    assert after_cooldown is not None
    assert after_cooldown.event_id == 2


def test_event_carries_only_no_helmet_detections():
    machine = ComplianceStateMachine(grace_frames=15, cooldown_seconds=5)
    event = machine.update([_det("helmet"), _det("no_helmet")], _t(0))
    assert event is not None
    assert len(event.detections) == 1
    assert event.detections[0].class_name == "no_helmet"
