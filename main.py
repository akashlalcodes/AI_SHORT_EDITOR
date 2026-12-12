from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import config
from analyzer import analyze_clip
from renderer import render_clip
from subtitle_engine import generate_subtitles
from transcriber import transcribe_video
from vision import analyze_video, summarize_vision


# ============================================================
# HELPERS
# ============================================================

def print_section(title: str) -> None:
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def save_debug_json(filename: str, data: dict) -> Path:
    path = config.TEMP_DIR / filename
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
    return path


def discover_input_videos(input_dir: Path = config.INPUT_DIR) -> list[Path]:
    """
    Find all supported video files inside input_dir, sorted alphabetically.
    """
    if not input_dir.exists():
        return []

    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in config.SUPPORTED_VIDEO_EXTENSIONS
    )


def build_output_path(video_path: Path) -> Path:
    """
    Map an input clip to its distinct output file path.
    """
    filename = f"{video_path.stem}{config.OUTPUT_SUFFIX}{config.OUTPUT_EXTENSION}"
    return config.OUTPUT_DIR / filename


# ============================================================
# SINGLE CLIP PIPELINE
# ============================================================

def process_video(
    video_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found:\n{video_path}")

    resolved_output = Path(output_path) if output_path else build_output_path(video_path)

    # --------------------------------------------------------
    # STEP 1 — TRANSCRIPTION
    # --------------------------------------------------------
    print_section(f"STEP 1 — TRANSCRIPTION ({video_path.name})")
    transcript = transcribe_video(video_path)
    print(f"[MAIN] Transcript length: {len(transcript.get('text', ''))} characters")

    # --------------------------------------------------------
    # STEP 2 — VISUAL ANALYSIS
    # --------------------------------------------------------
    print_section(f"STEP 2 — VISUAL ANALYSIS ({video_path.name})")
    vision_data = analyze_video(
        video_path,
        sample_every_n_frames=config.VISION_SAMPLE_EVERY_N_FRAMES,
    )
    vision_summary = summarize_vision(vision_data)
    vision_data["summary"] = vision_summary

    print("[MAIN] Vision summary:")
    print(json.dumps(vision_summary, indent=2))

    if config.SAVE_DEBUG_FILES:
        save_debug_json(f"{video_path.stem}_vision_debug.json", vision_data)

    # --------------------------------------------------------
    # STEP 3 — EDITORIAL ANALYSIS
    # --------------------------------------------------------
    print_section(f"STEP 3 — EDITORIAL ANALYSIS ({video_path.name})")
    editorial_plan = analyze_clip(transcript, vision_data)

    print("[MAIN] Editorial plan:")
    print(json.dumps(editorial_plan, indent=2, ensure_ascii=False))

    if config.SAVE_DEBUG_FILES:
        save_debug_json(f"{video_path.stem}_editorial_plan.json", editorial_plan)

    # --------------------------------------------------------
    # STEP 4 — SUBTITLE GENERATION
    # --------------------------------------------------------
    print_section(f"STEP 4 — SUBTITLE GENERATION ({video_path.name})")
    subtitles = generate_subtitles(
        transcript,
        emphasis_words=editorial_plan.get("subtitle_emphasis_words", []),
    )
    print(f"[MAIN] Generated {len(subtitles)} subtitle chunks.")

    # --------------------------------------------------------
    # STEP 5 — RENDER
    # --------------------------------------------------------
    print_section(f"STEP 5 — FINAL RENDER ({video_path.name})")
    render_clip(
        source_video=video_path,
        vision_data=vision_data,
        editorial_plan=editorial_plan,
        subtitles=subtitles,
        output_path=resolved_output,
    )

    print_section(f"CLIP COMPLETE — {resolved_output.name}")
    print(f"[MAIN] Output: {resolved_output}")
    return resolved_output


# ============================================================
# BATCH ENTRY POINT
# ============================================================

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert pre-cut clips into vertical Reels/Shorts."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Optional specific video file(s). If omitted, processes all clips in input/.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-render clips even if the output file already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    print(
        "\n"
        "============================================================\n"
        "              AI SHORT EDITOR\n"
        "============================================================"
    )
    print(f"\n[MAIN] Project directory: {config.BASE_DIR}")
    print(f"[MAIN] Input directory:   {config.INPUT_DIR}")
    print(f"[MAIN] Output directory:  {config.OUTPUT_DIR}")

    config.ensure_directories()

    if args.inputs:
        video_files = [Path(p) for p in args.inputs]
    else:
        video_files = discover_input_videos()

    if not video_files:
        print(f"\n[MAIN] No supported video files found in {config.INPUT_DIR}.")
        return

    print(f"[MAIN] Found {len(video_files)} video(s) to check.")

    succeeded: list[Path] = []
    skipped: list[Path] = []
    failed: list[tuple[Path, str]] = []

    try:
        for index, video_path in enumerate(video_files, start=1):
            expected_output = build_output_path(video_path)
            if expected_output.exists() and not args.force:
                print(
                    f"\n[MAIN] [{index}/{len(video_files)}] Skipping {video_path.name} "
                    f"(already exists: {expected_output.name}). Use --force to overwrite."
                )
                skipped.append(expected_output)
                continue

            print(f"\n[MAIN] [{index}/{len(video_files)}] Processing {video_path.name}...")
            try:
                out = process_video(video_path, output_path=expected_output)
                succeeded.append(out)
            except Exception as exc:
                print("\n============================================================")
                print(f"CLIP ERROR ({video_path.name})")
                print("============================================================")
                traceback.print_exc()
                failed.append((video_path, f"{type(exc).__name__}: {exc}"))

    except KeyboardInterrupt:
        print("\n[MAIN] Batch process interrupted by user.")

    print_section("BATCH SUMMARY")
    print(f"Rendered: {len(succeeded)}")
    print(f"Skipped:  {len(skipped)}")
    print(f"Failed:   {len(failed)}")
    for path, err in failed:
        print(f"  - {path.name}: {err}")


if __name__ == "__main__":
    main()
