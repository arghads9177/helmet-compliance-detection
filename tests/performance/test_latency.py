"""Phase 7 performance testing: measure `Predictor.predict` latency/FPS on real test-split
images against the spec §14 NFR budget, and record the numbers in `docs/reports/` -- the
per-frame model forward pass is the dominant cost in the deployed pipeline (state machine
and evidence drawing are cheap by comparison), so this is what the <1s end-to-end budget
actually gates on.

The PRD's 15-20 FPS (GPU) / 10-15 FPS (CPU) targets assume dedicated inference hardware;
this dev machine is a shared CPU box, so FPS is measured and reported honestly rather than
hard-asserted against those numbers -- the same caveat pattern already used for the
hardware-dependent steps in Phases 4-6. The hard-asserted budget is the one number the
spec states independent of hardware: end-to-end latency under 1 second.
"""
from __future__ import annotations

import statistics
import time
from pathlib import Path

import cv2
import pytest

from ml.evaluation.metadata import find_latest_metadata
from ml.inference.predictor import Predictor
from scripts.utilities.config import load_config

MODEL_WEIGHTS = Path("ml/models/best.pt")
EXPERIMENT_RESULTS_DIR = Path("artifacts/experiment_results")
REPORTS_DIR = Path("docs/reports")


def _promoted_metadata() -> dict | None:
    return find_latest_metadata(EXPERIMENT_RESULTS_DIR)


def _round_name() -> str:
    metadata = _promoted_metadata()
    return metadata["version"] if metadata else "round1"


def _test_images_dir() -> Path:
    # Resolved from the promoted model's own metadata (dataset.processed_dir), not
    # hardcoded to data/processed/ -- different dataset versions are not interchangeable
    # (e.g. helmet-dataset-v3's head-level boxes vs helmet-dataset-v2's full-person
    # boxes), and whichever version is promoted into ml/models/best.pt is the one this
    # test must measure against.
    metadata = _promoted_metadata()
    processed_dir = metadata["dataset"]["processed_dir"] if metadata else "data/processed"
    return Path(processed_dir) / "images" / "test"


TEST_IMAGES = _test_images_dir()


def _measure_latencies_ms(predictor: Predictor, image_paths: list[Path]) -> list[float]:
    latencies = []
    for path in image_paths:
        frame = cv2.imread(str(path))
        start = time.perf_counter()
        predictor.predict(frame)
        latencies.append((time.perf_counter() - start) * 1000)
    return latencies


def _write_report(round_name: str, latencies: list[float], budget_ms: float) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    avg = statistics.mean(latencies)
    median = statistics.median(latencies)
    p95 = sorted(latencies)[int(len(latencies) * 0.95) - 1]
    fps = 1000.0 / avg if avg else 0.0
    lines = [
        f"# Performance Report — {round_name}",
        "",
        f"`Predictor.predict` latency over {len(latencies)} real test-split images "
        "(CPU, this dev machine -- not the target GPU/edge hardware named in the PRD, "
        "see caveat below).",
        "",
        f"- Mean latency: {avg:.1f} ms",
        f"- Median latency: {median:.1f} ms",
        f"- p95 latency: {p95:.1f} ms",
        f"- Derived FPS (1000 / mean latency): {fps:.2f}",
        "",
        "## Verdict vs spec §14 NFRs",
        "",
        f"- End-to-end latency budget (< {budget_ms:.0f} ms, hardware-agnostic): "
        f"{'✅ met' if avg < budget_ms else '❌ NOT met'} (mean {avg:.1f} ms).",
        "- FPS targets (15-20 FPS GPU / 10-15 FPS CPU) are **not asserted here** -- this "
        "dev environment has no dedicated GPU and is not the target deployment hardware "
        "(Phase 8). The measured FPS above is reported for the record; re-measure on "
        "target hardware during Phase 8 deployment before treating it as a pass/fail.",
    ]
    out_path = REPORTS_DIR / f"performance_{round_name}.md"
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


@pytest.mark.skipif(not MODEL_WEIGHTS.exists(), reason="no promoted model to measure")
@pytest.mark.skipif(not TEST_IMAGES.exists(), reason="no test split available")
def test_predict_latency_meets_end_to_end_budget():
    inference_cfg = load_config("inference")
    testing_cfg = load_config("testing")
    predictor = Predictor.from_config(inference_cfg)

    image_paths = sorted(TEST_IMAGES.glob("*.jpg"))[: testing_cfg["performance"]["fps_sample_images"]]
    assert image_paths, "expected at least one test image to measure against"

    # Warm-up call excluded from timing -- first inference pays one-time model/CUDA
    # graph setup cost that a running service only pays once at startup, not per frame.
    predictor.predict(cv2.imread(str(image_paths[0])))

    latencies = _measure_latencies_ms(predictor, image_paths)
    budget_ms = testing_cfg["performance"]["max_latency_ms"]
    _write_report(_round_name(), latencies, budget_ms)

    avg_latency = statistics.mean(latencies)
    assert avg_latency < budget_ms, (
        f"mean predict latency {avg_latency:.1f}ms exceeds the {budget_ms}ms end-to-end budget"
    )
