from ml.evaluation.targets import check_targets

TARGETS = {"map50_min": 0.75, "no_helmet_precision_min": 0.80, "no_helmet_recall_min": 0.80}


def _metrics(map50, no_helmet_precision, no_helmet_recall):
    return {
        "mAP50": map50,
        "mAP50_95": map50 - 0.2,
        "per_class": {
            "helmet": {"precision": 0.9, "recall": 0.9, "AP50": 0.9},
            "no_helmet": {"precision": no_helmet_precision, "recall": no_helmet_recall, "AP50": 0.9},
        },
    }


def test_all_targets_met():
    report = check_targets(_metrics(0.893, 0.911, 0.85), TARGETS)
    assert report.all_met
    assert report.unmet == []
    assert len(report.checks) == 3


def test_one_target_unmet_is_reported_by_name():
    report = check_targets(_metrics(0.893, 0.911, 0.7905), TARGETS)
    assert not report.all_met
    assert [c.name for c in report.unmet] == ["no_helmet recall"]


def test_target_exactly_at_threshold_counts_as_met():
    report = check_targets(_metrics(0.75, 0.80, 0.80), TARGETS)
    assert report.all_met


def test_check_actual_values_recorded():
    report = check_targets(_metrics(0.893, 0.911, 0.7905), TARGETS)
    by_name = {c.name: c for c in report.checks}
    assert by_name["mAP50 (overall)"].actual == 0.893
    assert by_name["no_helmet precision"].target == 0.80
