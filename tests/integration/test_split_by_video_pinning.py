"""Session pinning in the video split. With few clips, a random session shuffle can put
every clip containing a class into one split -- Round 2's first split sent all three
hardhat clips to train, leaving val/test with no mobile-domain `helmet` examples at all.
Pinning makes per-split class coverage explicit."""
import pytest

from scripts.dataset_split.split_by_video import assign_sessions, parse_pins


def test_pinned_sessions_land_in_their_requested_split():
    sessions = [f"video_{i}" for i in range(1, 14)]

    result = assign_sessions(
        sessions, 0.8, 0.1, 0.1, seed=42,
        pinned={"video_12": "val", "video_13": "test"},
    )

    assert result["video_12"] == "val"
    assert result["video_13"] == "test"
    assert len(result) == 13


def test_unpinned_sessions_fill_remaining_capacity():
    sessions = [f"video_{i}" for i in range(1, 14)]

    result = assign_sessions(
        sessions, 0.8, 0.1, 0.1, seed=42,
        pinned={"video_1": "val", "video_12": "val", "video_7": "test", "video_13": "test"},
    )

    counts = {s: sum(1 for v in result.values() if v == s) for s in ("train", "val", "test")}
    # val capacity (1) and test capacity (2) are consumed by the pins, so the remaining
    # nine sessions all go to train rather than displacing a pin.
    assert counts == {"train": 9, "val": 2, "test": 2}


def test_assignment_is_deterministic_for_a_given_seed():
    sessions = [f"video_{i}" for i in range(1, 14)]
    pins = {"video_12": "val"}

    first = assign_sessions(sessions, 0.8, 0.1, 0.1, seed=7, pinned=pins)
    second = assign_sessions(sessions, 0.8, 0.1, 0.1, seed=7, pinned=pins)

    assert first == second


def test_unknown_pinned_session_is_rejected():
    with pytest.raises(ValueError, match="no such session"):
        assign_sessions(["video_1"], 0.8, 0.1, 0.1, pinned={"video_99": "val"})


def test_unknown_pinned_split_is_rejected():
    with pytest.raises(ValueError, match="no such split"):
        assign_sessions(["video_1"], 0.8, 0.1, 0.1, pinned={"video_1": "validation"})


def test_fractions_must_sum_to_one():
    with pytest.raises(ValueError):
        assign_sessions(["video_1"], 0.8, 0.8, 0.8)


def test_pins_beyond_capacity_fall_back_to_train():
    """Every session pinned away from train still leaves the unpinned ones somewhere
    valid rather than silently dropped."""
    sessions = ["a", "b", "c"]

    result = assign_sessions(
        sessions, 0.8, 0.1, 0.1, pinned={"a": "test", "b": "test", "c": "test"}
    )

    assert result == {"a": "test", "b": "test", "c": "test"}


def test_parse_pins_reads_name_equals_split():
    assert parse_pins(["video_12=val", "video_13=test"]) == {
        "video_12": "val", "video_13": "test"
    }


def test_parse_pins_rejects_malformed_input():
    with pytest.raises(ValueError, match="NAME=SPLIT"):
        parse_pins(["video_12"])
