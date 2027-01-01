"""Command-line entry point.

Stage 1 usage (from the project folder, venv activated):
    python main.py --video samples/synthetic_horn_test.mp4

Java comparison: this file plays the role of the class with `public static void main`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from horn_detector.audio_extract import AudioExtractionError, extract_audio
from horn_detector.config import ConfigError, load_config, resolve_path
from horn_detector.horn_audio import detect_horns
from horn_detector.plotting import save_detection_plot
from horn_detector.report import events_to_rows, write_reports

log = logging.getLogger("main")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect vehicle horns in a traffic video (Stage 1: audio only).")
    parser.add_argument("--video", required=True, help="path to an mp4 (or other ffmpeg-readable) video")
    parser.add_argument("--config", default=None, help="path to a config YAML (default: config.yaml)")
    parser.add_argument("--out", default=None, help="output folder (default: paths.output_dir from config)")
    parser.add_argument("--mode", choices=["model", "signal", "combined"], default=None,
                        help="override audio.mode from the config")
    parser.add_argument("--no-plot", action="store_true", help="skip the diagnostic plot")
    return parser.parse_args()


def run_stage1(args: argparse.Namespace) -> int:
    """Run Stage 1. Returns a process exit code (0 = success)."""
    cfg = load_config(args.config)
    if args.mode:
        cfg.audio.mode = args.mode

    video_path = Path(args.video)
    out_dir = Path(args.out) if args.out else resolve_path(cfg.paths.output_dir)
    models_dir = resolve_path(cfg.paths.models_dir)
    stem = video_path.stem

    # 1. Audio extraction
    wav_path = out_dir / f"{stem}_audio.wav"
    samples = extract_audio(video_path, wav_path, cfg.audio.sample_rate, cfg.audio.ffmpeg_path)
    sample_rate = cfg.audio.sample_rate

    # 2. Horn detection
    result = detect_horns(samples, sample_rate, cfg, models_dir)

    # 3. Print the events
    print()
    print(f"Horn events in {video_path.name}  (mode: {result.mode_used})")
    if not result.events:
        print("  none detected")
    else:
        print(f"  {'#':>3}  {'start (s)':>9}  {'end (s)':>8}  {'dur (s)':>8}  {'confidence':>10}  detector")
        for row in events_to_rows(result.events):
            print(f"  {row['event_id']:>3}  {row['start_s']:>9.2f}  {row['end_s']:>8.2f}  "
                  f"{row['duration_s']:>8.2f}  {row['confidence']:>10.2f}  {row['detector']}")
    for note in result.notes:
        print(f"  NOTE: {note}")

    # 4. Save reports and plot
    metadata = {
        "video": str(video_path),
        "audio_duration_s": round(len(samples) / sample_rate, 2),
        "stage": 1,
        "mode_used": result.mode_used,
        "model": cfg.model.name if result.mode_used != "signal" else None,
        "notes": result.notes,
    }
    paths = write_reports(events_to_rows(result.events), metadata, out_dir, stem)
    if cfg.plot.enabled and not args.no_plot:
        plot_path = out_dir / f"{stem}_horns.png"
        save_detection_plot(samples, sample_rate, result, plot_path, f"{video_path.name} - horn detection", cfg.plot)
        paths.append(plot_path)

    print("\nFiles written:")
    for path in paths + [wav_path]:
        print(f"  {path}")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    args = parse_args()
    try:
        return run_stage1(args)
    except (ConfigError, AudioExtractionError) as error:
        # Expected problems: show a clean message instead of a stack trace.
        log.error("%s", error)
        return 2
    except Exception:  # noqa: BLE001 - last-resort handler: log the full traceback, exit non-zero
        log.exception("Unexpected error")
        return 1


if __name__ == "__main__":   # only true when run as a script, like Java's main() being the entry point
    sys.exit(main())
