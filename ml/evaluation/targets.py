"""Compare a training round's test-split metrics against the PRD §2 numeric success
criteria (`configs/evaluation.yaml` -> targets).

The thresholds are round-independent: Round 1 and Round 2 are graded against the same
bar. Only the `metrics` dict passed in changes between rounds, so this module needs no
edits when Round 2 lands -- callers just feed it a different round's test_metrics.json.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TargetCheck:
    name: str
    target: float
    actual: float
    met: bool


@dataclass
class TargetsReport:
    checks: list[TargetCheck] = field(default_factory=list)

    @property
    def all_met(self) -> bool:
        return all(check.met for check in self.checks)

    @property
    def unmet(self) -> list[TargetCheck]:
        return [check for check in self.checks if not check.met]


def check_targets(metrics: dict, targets: dict) -> TargetsReport:
    """`metrics` is a round's test_metrics.json content (mAP50, mAP50_95, per_class).
    `targets` is configs/evaluation.yaml's `targets` block."""
    no_helmet = metrics["per_class"]["no_helmet"]
    checks = [
        TargetCheck(
            name="mAP50 (overall)",
            target=targets["map50_min"],
            actual=metrics["mAP50"],
            met=metrics["mAP50"] >= targets["map50_min"],
        ),
        TargetCheck(
            name="no_helmet precision",
            target=targets["no_helmet_precision_min"],
            actual=no_helmet["precision"],
            met=no_helmet["precision"] >= targets["no_helmet_precision_min"],
        ),
        TargetCheck(
            name="no_helmet recall",
            target=targets["no_helmet_recall_min"],
            actual=no_helmet["recall"],
            met=no_helmet["recall"] >= targets["no_helmet_recall_min"],
        ),
    ]
    return TargetsReport(checks=checks)
