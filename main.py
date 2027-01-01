"""Command-line entry point.

Usage (from the project folder, venv activated):
    python main.py --video samples/synthetic_horn_test.mp4                       # Stage 1: horns (audio)
    python main.py --video clip.mp4 --stages vision --select-signal               # Stage 2: vehicles + signal
    python main.py --video clip.mp4 --stages audio vision                         # both
    python main.py --video clip.mp4 --stages attribution                          # Stage 3: who honked?
                                                                                  # (reuses saved audio + vision results)

Java comparison: this file plays the role of the class with `public static void main`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from horn_detector.audio_extract import AudioExtractionError, extract_audio
from horn_detector.config import Config, ConfigError, load_config, resolve_path
from horn_detector.events import HornEvent
from horn_detector.horn_audio import detect_horns
from horn_detector.plotting import save_detection_plot
from horn_detector.report import events_to_rows, write_reports

log = logging.getLogger("main")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect vehicle horns in a traffic video.")
    parser.add_argument("--video", required=True, help="path to an mp4 (or other ffmpeg-readable) video")
    parser.add_argument("--stages", nargs="+", choices=["audio", "vision", "attribution"], default=["audio"],
                        help="which parts to run: 'audio' (Stage 1: horns), 'vision' (Stage 2: vehicles + "
                             "signal) and/or 'attribution' (Stage 3: likely honking vehicle). Stage 3 reuses "
                             "the saved results of Stages 1 and 2 if they were not run in the same command. "
                             "Default: audio")
    parser.add_argument("--config", default=None, help="path to a config YAML (default: config.yaml)")
    parser.add_argument("--out", default=None, help="output folder (default: paths.output_dir from config)")
    parser.add_argument("--mode", choices=["model", "signal", "combined"], default=None,
                        help="override audio.mode from the config")
    parser.add_argument("--no-plot", action="store_true", help="skip the diagnostic horn plot")
    parser.add_argument("--select-signal", action="store_true",
                        help="vision: open the first frame and drag a box around the traffic signal")
    parser.add_argument("--signal-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                        help="vision: traffic signal region in pixels (alternative to --select-signal)")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="vision: only process the first N seconds of the video")
    parser.add_argument("--no-video", action="store_true", help="vision: do not write the annotated video")
    parser.add_argument("--horns-json", default=None,
                        help="attribution: Stage 1 result to use (default: <out>/<clip>_horns.json)")
    parser.add_argument("--tracks-csv", default=None,
                        help="attribution: Stage 2 tracks CSV to use (default: <out>/<clip>_tracks.csv; "
                             "the matching _scene.json must sit next to it)")
    parser.add_argument("--previews", type=int, default=3, metavar="N",
                        help="attribution: save a picture with the ranked candidates for the first N horns "
                             "(0 = none, default 3)")
    return parser.parse_args()


def run_audio_stage(args: argparse.Namespace, cfg: Config, video_path: Path, out_dir: Path) -> List[HornEvent]:
    """Stage 1: extract audio, detect horns, print, save CSV/JSON and plot. Returns the horn events."""
    models_dir = resolve_path(cfg.paths.models_dir)
    stem = video_path.stem

    wav_path = out_dir / f"{stem}_audio.wav"
    samples = extract_audio(video_path, wav_path, cfg.audio.sample_rate, cfg.audio.ffmpeg_path)
    sample_rate = cfg.audio.sample_rate

    result = detect_horns(samples, sample_rate, cfg, models_dir)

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

    print("\nFiles written (audio stage):")
    for path in paths + [wav_path]:
        print(f"  {path}")
    return result.events


def run_vision_stage(args: argparse.Namespace, cfg: Config, video_path: Path, out_dir: Path):
    """Stage 2: track vehicles, moving/stopped, signal colour; write annotated video + tracks + summary.

    Returns the VideoAnalysis (see horn_detector/video_analysis.py).
    """
    # Imported here so that audio-only runs do not need to load OpenCV / YOLO at all.
    from horn_detector.traffic_light import select_signal_roi
    from horn_detector.video_analysis import analyze_video
    from horn_detector.vision_report import write_vision_reports

    models_dir = resolve_path(cfg.paths.models_dir)
    stem = video_path.stem
    out_video = None if args.no_video else out_dir / f"{stem}_annotated.mp4"

    callback = select_signal_roi if args.select_signal else None
    analysis = analyze_video(video_path, cfg, models_dir, out_video, signal_roi=args.signal_roi,
                             max_seconds=args.max_seconds, first_frame_callback=callback)

    print()
    print(f"Vision results for {video_path.name}: {len(analysis.frames)} frames "
          f"({analysis.info.width}x{analysis.info.height} at {analysis.info.fps:.1f} fps)")
    if analysis.summaries:
        print(f"  {'id':>4}  {'type':<11} {'first (s)':>9} {'last (s)':>9} {'frames':>7}  moving")
        for v in analysis.summaries:
            print(f"  {v.track_id:>4}  {v.vehicle_type:<11} {v.first_s:>9.1f} {v.last_s:>9.1f} {v.frames:>7}  "
                  f"{v.moving_fraction:>5.0%}")
    else:
        print("  no vehicles tracked")
    if analysis.has_signal_region:
        print("  signal timeline: " + ", ".join(f"{s} {a:.1f}-{b:.1f}s" for s, a, b in analysis.signal_segments))
    for note in analysis.notes:
        print(f"  NOTE: {note}")

    paths = write_vision_reports(analysis, video_path.name, out_dir, stem)
    if analysis.annotated_video:
        paths.append(analysis.annotated_video)
    print("\nFiles written (vision stage):")
    for path in paths:
        print(f"  {path}")
    return analysis


def run_attribution_stage(args: argparse.Namespace, cfg: Config, video_path: Path, out_dir: Path,
                          events: Optional[List[HornEvent]], analysis) -> None:
    """Stage 3: for every horn event, rank the vehicles that might have honked.

    `events` / `analysis` are the in-memory results of Stages 1 / 2 when they ran in this same command;
    None means "load the saved files instead" (so you can re-run this quick stage while tuning).
    """
    from horn_detector.attribution import attribute_event
    from horn_detector.attribution_preview import save_previews
    from horn_detector.attribution_report import load_horn_events, load_tracks, write_attribution_reports

    stem = video_path.stem
    if events is None:
        events = load_horn_events(Path(args.horns_json) if args.horns_json else out_dir / f"{stem}_horns.json")
    if analysis is not None:
        frames, fps = analysis.frames, analysis.info.fps
        width, height = analysis.info.width, analysis.info.height
    else:
        tracks_csv = Path(args.tracks_csv) if args.tracks_csv else out_dir / f"{stem}_tracks.csv"
        scene_json = tracks_csv.with_name(tracks_csv.name.replace("_tracks.csv", "_scene.json"))
        frames, fps, width, height = load_tracks(tracks_csv, scene_json)

    attributions = [attribute_event(number, e.start_s, e.end_s, frames, width, height, fps, cfg.attribution)
                    for number, e in enumerate(events, start=1)]

    print()
    print(f"Likely honking vehicle per horn in {video_path.name}  (a ranked GUESS from the picture, not the sound)")
    if not attributions:
        print("  no horn events to attribute")
    for attribution in attributions:
        print(f"  Horn #{attribution.event_id}  {attribution.start_s:.2f}-{attribution.end_s:.2f}s")
        for rank, c in enumerate(attribution.candidates, start=1):
            print(f"      {rank}. vehicle #{c.track_id} ({c.vehicle_type})  confidence {c.confidence:.0%}  "
                  f"[close {c.proximity:.2f}, blocked {c.blocked:.2f}, stopped {c.stopped:.2f}]")
        print(f"      -  {attribution.off_screen.vehicle_type}  confidence {attribution.off_screen.confidence:.0%}")
        if not attribution.candidates:
            print("      (no vehicle visible for long enough)")
    if attributions:
        print(f"  NOTE: {attributions[0].notes[0]}")

    paths = write_attribution_reports(attributions, events, video_path.name, out_dir, stem)
    paths += save_previews(video_path, attributions, out_dir, stem, args.previews)
    print("\nFiles written (attribution stage):")
    for path in paths:
        print(f"  {path}")


def run(args: argparse.Namespace) -> int:
    """Load the config and run the requested stages. Returns a process exit code (0 = success)."""
    cfg = load_config(args.config)
    if args.mode:
        cfg.audio.mode = args.mode
    video_path = Path(args.video)
    out_dir = Path(args.out) if args.out else resolve_path(cfg.paths.output_dir)

    events = analysis = None     # stay None unless that stage runs now; Stage 3 then loads saved files
    if "audio" in args.stages:
        events = run_audio_stage(args, cfg, video_path, out_dir)
    if "vision" in args.stages:
        analysis = run_vision_stage(args, cfg, video_path, out_dir)
    if "attribution" in args.stages:
        run_attribution_stage(args, cfg, video_path, out_dir, events, analysis)
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    args = parse_args()

    # Imported here (not at the top) so that audio-only runs do not need OpenCV installed.
    expected_errors = [ConfigError, AudioExtractionError]
    try:
        from horn_detector.video_io import VideoError
        from horn_detector.vehicles import VehicleModelError
        from horn_detector.attribution_report import MissingInputError
        expected_errors += [VideoError, VehicleModelError, MissingInputError]
    except ImportError:
        pass

    try:
        return run(args)
    except tuple(expected_errors) as error:
        # Expected problems: show a clean message instead of a stack trace.
        log.error("%s", error)
        return 2
    except Exception:  # noqa: BLE001 - last-resort handler: log the full traceback, exit non-zero
        log.exception("Unexpected error")
        return 1


if __name__ == "__main__":   # only true when run as a script, like Java's main() being the entry point
    sys.exit(main())
