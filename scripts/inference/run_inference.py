"""Phase 4 CLI entry point -- thin wrapper over ml.inference / ml.postprocessing, one
subcommand per input mode. This is the only place `configs/inference.yaml` is read and
`setup_logging()` is called for inference; api-services (Phase 5) reads the same config
but wires the pipeline into its own background worker instead of this CLI.

Usage:
    uv run python -m scripts.inference.run_inference image --source path/to/image.jpg
    uv run python -m scripts.inference.run_inference video --source path/to/clip.mp4
    uv run python -m scripts.inference.run_inference webcam --device 0
    uv run python -m scripts.inference.run_inference stream --source http://192.168.x.x:8080/video
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ml.inference.image import run_on_image
from ml.inference.predictor import Predictor
from ml.inference.video import run_stream
from ml.postprocessing.compliance_state import ComplianceStateMachine
from scripts.utilities.config import load_config
from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def build_predictor(cfg: dict) -> Predictor:
    return Predictor.from_config(cfg)


def build_state_machine(cfg: dict) -> ComplianceStateMachine:
    return ComplianceStateMachine(
        grace_frames=cfg["violation_grace_frames"],
        cooldown_seconds=cfg["alert_cooldown_seconds"],
    )


def run_image(args: argparse.Namespace, cfg: dict) -> None:
    predictor = build_predictor(cfg)
    output_path, detections = run_on_image(predictor, Path(args.source), Path(cfg["output"]["images_dir"]))
    logger.info("Wrote %s (%d detections)", output_path, len(detections))


def run_video(args: argparse.Namespace, cfg: dict) -> None:
    predictor = build_predictor(cfg)
    state_machine = build_state_machine(cfg)
    output_path = Path(cfg["output"]["videos_dir"]) / f"{Path(args.source).stem}_annotated.mp4"
    stats = run_stream(
        predictor,
        args.source,
        output_video_path=output_path,
        state_machine=state_machine,
        evidence_dir=Path(cfg["output"]["images_dir"]),
        max_frames=args.max_frames,
    )
    logger.info("Video inference: %d frames, %d events", stats.frames_processed, stats.events_emitted)


def run_webcam(args: argparse.Namespace, cfg: dict) -> None:
    predictor = build_predictor(cfg)
    state_machine = build_state_machine(cfg)
    output_path = Path(cfg["output"]["videos_dir"]) / f"webcam_{args.device}.mp4"
    stats = run_stream(
        predictor,
        args.device,
        output_video_path=output_path,
        state_machine=state_machine,
        evidence_dir=Path(cfg["output"]["images_dir"]),
        max_frames=args.max_frames,
    )
    logger.info("Webcam inference: %d frames, %d events", stats.frames_processed, stats.events_emitted)


def run_stream_mode(args: argparse.Namespace, cfg: dict) -> None:
    predictor = build_predictor(cfg)
    state_machine = build_state_machine(cfg)
    output_path = Path(cfg["output"]["rtsp_dir"]) / "stream_annotated.mp4"
    stats = run_stream(
        predictor,
        args.source,
        output_video_path=output_path,
        state_machine=state_machine,
        evidence_dir=Path(cfg["output"]["images_dir"]),
        max_frames=args.max_frames,
    )
    logger.info("Stream inference: %d frames, %d events", stats.frames_processed, stats.events_emitted)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    image_parser = subparsers.add_parser("image", help="Run inference on a single image")
    image_parser.add_argument("--source", required=True, help="Path to input image")
    image_parser.set_defaults(func=run_image)

    video_parser = subparsers.add_parser("video", help="Run inference on a video file")
    video_parser.add_argument("--source", required=True, help="Path to input video")
    video_parser.add_argument("--max-frames", type=int, default=None)
    video_parser.set_defaults(func=run_video)

    webcam_parser = subparsers.add_parser("webcam", help="Run inference on a local webcam")
    webcam_parser.add_argument("--device", type=int, default=0, help="OpenCV device index")
    webcam_parser.add_argument("--max-frames", type=int, default=None)
    webcam_parser.set_defaults(func=run_webcam)

    stream_parser = subparsers.add_parser("stream", help="Run inference on an MJPEG/HTTP mobile-camera stream")
    stream_parser.add_argument("--source", required=True, help="Stream URL, e.g. http://192.168.x.x:8080/video")
    stream_parser.add_argument("--max-frames", type=int, default=None)
    stream_parser.set_defaults(func=run_stream_mode)

    args = parser.parse_args()

    setup_logging()
    cfg = load_config("inference")
    args.func(args, cfg)


if __name__ == "__main__":
    main()
