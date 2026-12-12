from __future__ import annotations

import shutil
import subprocess
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import config
from framing_engine import get_video_info, process_video_frames


# ============================================================
# FONT LOADING & ALPHA COMPOSITING
# ============================================================

@lru_cache(maxsize=16)
def _load_font(
    candidates: tuple[str, ...],
    size: int,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """
    Load the first available TrueType font from candidates, with cache.
    """
    for path_str in candidates:
        path = Path(path_str)
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _alpha_composite_rgba_onto_bgr(
    canvas_bgr: np.ndarray,
    overlay_rgba: np.ndarray,
    center_x: int,
    center_y: int,
) -> None:
    """
    Alpha-composite an RGBA Pillow overlay onto a BGR OpenCV canvas in-place.
    """
    ov_h, ov_w = overlay_rgba.shape[:2]
    can_h, can_w = canvas_bgr.shape[:2]

    x0 = center_x - ov_w // 2
    y0 = center_y - ov_h // 2
    x1 = x0 + ov_w
    y1 = y0 + ov_h

    # Clip to canvas boundaries.
    src_x0 = max(0, -x0)
    src_y0 = max(0, -y0)
    dst_x0 = max(0, x0)
    dst_y0 = max(0, y0)
    dst_x1 = min(can_w, x1)
    dst_y1 = min(can_h, y1)

    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return

    src_x1 = src_x0 + (dst_x1 - dst_x0)
    src_y1 = src_y0 + (dst_y1 - dst_y0)

    patch = overlay_rgba[src_y0:src_y1, src_x0:src_x1]
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0

    # Convert RGB -> BGR to match OpenCV canvas.
    fg_bgr = patch[:, :, [2, 1, 0]].astype(np.float32)
    bg_bgr = canvas_bgr[dst_y0:dst_y1, dst_x0:dst_x1].astype(np.float32)

    blended = fg_bgr * alpha + bg_bgr * (1.0 - alpha)
    canvas_bgr[dst_y0:dst_y1, dst_x0:dst_x1] = blended.astype(np.uint8)


def _measure_text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    stroke_width: int = 0,
) -> int:
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    return int(bbox[2] - bbox[0])


# ============================================================
# BLURRED BACKGROUND & FOREGROUND PLACEMENT
# ============================================================

def create_blurred_canvas(source_frame: np.ndarray) -> np.ndarray:
    """
    Create a 1080x1920 darkened blurred background from the source frame.
    Downscales first for creamy blur quality and high speed.
    """
    src_h, src_w = source_frame.shape[:2]
    target_aspect = config.CANVAS_WIDTH / float(config.CANVAS_HEIGHT)
    src_aspect = src_w / float(src_h)

    if src_aspect > target_aspect:
        crop_w = max(2, int(round(src_h * target_aspect)))
        x0 = max(0, (src_w - crop_w) // 2)
        bg_crop = source_frame[:, x0 : x0 + crop_w]
    else:
        crop_h = max(2, int(round(src_w / target_aspect)))
        y0 = max(0, (src_h - crop_h) // 2)
        bg_crop = source_frame[y0 : y0 + crop_h, :]

    small = cv2.resize(
        bg_crop,
        (config.BLUR_DOWNSCALE_WIDTH, config.BLUR_DOWNSCALE_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )

    k = max(3, int(config.BLUR_KERNEL_SIZE))
    if k % 2 == 0:
        k += 1

    blurred_small = cv2.GaussianBlur(small, (k, k), 0)
    darkened_small = np.clip(
        blurred_small.astype(np.float32) * config.BLUR_BRIGHTNESS,
        0,
        255,
    ).astype(np.uint8)

    return cv2.resize(
        darkened_small,
        (config.CANVAS_WIDTH, config.CANVAS_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )


def place_foreground_video(
    canvas: np.ndarray,
    video_frame: np.ndarray,
) -> None:
    """
    Place the sharp cropped foreground video onto the blurred portrait canvas.
    """
    fg_h, fg_w = video_frame.shape[:2]
    x0 = max(0, (config.CANVAS_WIDTH - fg_w) // 2)
    y0 = config.VIDEO_CENTER_Y - (fg_h // 2)
    y0 = max(0, min(config.CANVAS_HEIGHT - fg_h, y0))

    canvas[y0 : y0 + fg_h, x0 : x0 + fg_w] = video_frame

    thickness = config.VIDEO_BORDER_THICKNESS
    if thickness > 0:
        color_bgr = (
            config.VIDEO_BORDER_COLOR[2],
            config.VIDEO_BORDER_COLOR[1],
            config.VIDEO_BORDER_COLOR[0],
        )
        cv2.line(canvas, (x0, y0), (x0 + fg_w - 1, y0), color_bgr, thickness)
        cv2.line(
            canvas,
            (x0, y0 + fg_h - 1),
            (x0 + fg_w - 1, y0 + fg_h - 1),
            color_bgr,
            thickness,
        )


# ============================================================
# HOOK PILL OVERLAY (PRE-RENDERED ONCE PER CLIP)
# ============================================================

def _wrap_words_by_pixel_width(
    draw: ImageDraw.ImageDraw,
    words: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    stroke_width: int = 0,
) -> list[str]:
    """
    Wrap words into lines that stay within max_width pixels.
    """
    if not words:
        return []

    lines: list[str] = []
    current: list[str] = []

    for word in words:
        candidate = " ".join(current + [word])
        if not current or _measure_text_width(draw, candidate, font, stroke_width) <= max_width:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]

    if current:
        lines.append(" ".join(current))

    return lines


def build_hook_pill_overlay(hook_text: str) -> np.ndarray | None:
    """
    Render the top hook inside a rounded white pill box once per video.
    Returns an RGBA NumPy array ready for fast per-frame compositing.
    """
    if not hook_text or not hook_text.strip():
        return None

    text = " ".join(hook_text.split()).strip()
    font = _load_font(tuple(config.HOOK_FONT_CANDIDATES), config.HOOK_FONT_SIZE)

    dummy_img = Image.new("RGBA", (1, 1))
    dummy_draw = ImageDraw.Draw(dummy_img)

    max_text_width = (
        config.CANVAS_WIDTH
        - 2 * config.HOOK_MARGIN_X
        - 2 * config.HOOK_PILL_PAD_X
    )
    lines = _wrap_words_by_pixel_width(
        dummy_draw,
        text.split(),
        font,
        max_width=max(200, max_text_width),
    )
    if not lines:
        return None

    line_gap = max(6, int(config.HOOK_FONT_SIZE * 0.22))
    line_boxes = [dummy_draw.textbbox((0, 0), line, font=font) for line in lines]
    line_widths = [b[2] - b[0] for b in line_boxes]
    line_heights = [b[3] - b[1] for b in line_boxes]

    # Use a uniform line advance based on reference capital height for clean spacing.
    ref_box = dummy_draw.textbbox((0, 0), "Ay", font=font)
    line_advance = (ref_box[3] - ref_box[1]) + line_gap

    text_block_w = max(line_widths)
    text_block_h = line_advance * len(lines) - line_gap

    pill_w = text_block_w + 2 * config.HOOK_PILL_PAD_X
    pill_h = text_block_h + 2 * config.HOOK_PILL_PAD_Y

    shadow_pad = 24
    img_w = pill_w + 2 * shadow_pad
    img_h = pill_h + 2 * shadow_pad

    # Draw drop shadow first.
    shadow_img = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_img)
    shadow_draw.rounded_rectangle(
        (shadow_pad, shadow_pad + 6, shadow_pad + pill_w, shadow_pad + pill_h + 6),
        radius=config.HOOK_PILL_RADIUS,
        fill=(0, 0, 0, 140),
    )
    shadow_img = shadow_img.filter(ImageFilter.GaussianBlur(radius=10))

    # Draw white pill box.
    pill_draw = ImageDraw.Draw(shadow_img)
    pill_draw.rounded_rectangle(
        (shadow_pad, shadow_pad, shadow_pad + pill_w, shadow_pad + pill_h),
        radius=config.HOOK_PILL_RADIUS,
        fill=(*config.HOOK_PILL_COLOR, 245),
    )

    # Draw centered lines inside the pill.
    cur_y = shadow_pad + config.HOOK_PILL_PAD_Y - ref_box[1]
    for line, lw in zip(lines, line_widths):
        line_x = shadow_pad + (pill_w - lw) // 2
        pill_draw.text(
            (line_x, cur_y),
            line,
            font=font,
            fill=(*config.HOOK_TEXT_COLOR, 255),
        )
        cur_y += line_advance

    return np.array(shadow_img)


# ============================================================
# TIKTOK-STYLE SUBTITLE LOOKUP & RENDERING
# ============================================================

def get_active_subtitle(
    subtitles: list[dict[str, Any]],
    timestamp: float,
) -> dict[str, Any] | None:
    """
    Find the subtitle chunk active at the given timestamp.
    """
    for idx, subtitle in enumerate(subtitles):
        start = float(subtitle.get("start", 0.0))
        end = float(subtitle.get("end", 0.0))
        is_last = idx == len(subtitles) - 1
        if start <= timestamp and (timestamp < end or (is_last and timestamp <= end)):
            return subtitle
    return None


def _active_word_index(
    words: list[dict[str, Any]],
    timestamp: float,
) -> int:
    """
    Return the index of the word currently being spoken.
    Holds the most recently started word across tiny inter-word gaps.
    """
    last_started = -1
    for idx, word in enumerate(words):
        w_start = float(word.get("start", 0.0))
        w_end = float(word.get("end", w_start))
        if w_start <= timestamp <= w_end:
            return idx
        if w_start <= timestamp:
            last_started = idx
    return last_started


def _pop_scale_factor(elapsed: float) -> float:
    """
    Snappy TikTok-style pop-in scale curve over SUBTITLE_POP_DURATION seconds.
    """
    dur = config.SUBTITLE_POP_DURATION
    if dur <= 0 or elapsed >= dur:
        return 1.0

    progress = max(0.0, min(1.0, elapsed / dur))
    peak = config.SUBTITLE_POP_SCALE
    if progress < 0.55:
        t = progress / 0.55
        return 0.85 + (peak - 0.85) * t
    t = (progress - 0.55) / 0.45
    return peak - (peak - 1.0) * t


def draw_tiktok_subtitle(
    canvas: np.ndarray,
    subtitle: dict[str, Any] | None,
    timestamp: float,
) -> None:
    """
    Draw a bold TikTok-style subtitle chunk with pop-in animation and
    yellow/green active-word + AI-emphasis highlighting.
    """
    if not subtitle:
        return

    words = subtitle.get("words", [])
    if not words:
        return

    active_idx = _active_word_index(words, timestamp)
    font = _load_font(tuple(config.SUBTITLE_FONT_CANDIDATES), config.SUBTITLE_FONT_SIZE)
    stroke = config.SUBTITLE_OUTLINE_WIDTH

    dummy_img = Image.new("RGBA", (1, 1))
    dummy_draw = ImageDraw.Draw(dummy_img)

    prepared: list[tuple[str, tuple[int, int, int]]] = []
    for idx, word_obj in enumerate(words):
        raw_text = str(word_obj.get("word", "")).strip()
        if not raw_text:
            continue
        display_word = raw_text.upper() if config.SUBTITLE_UPPERCASE else raw_text
        is_active = idx == active_idx
        is_emphasis = bool(word_obj.get("emphasis", False))

        if is_emphasis:
            color = config.SUBTITLE_EMPHASIS_COLOR
        elif is_active:
            color = config.SUBTITLE_ACTIVE_COLOR
        else:
            color = config.SUBTITLE_TEXT_COLOR

        prepared.append((display_word, color))

    if not prepared:
        return

    max_line_w = config.CANVAS_WIDTH - 2 * config.SUBTITLE_MARGIN_X
    space_w = max(14, _measure_text_width(dummy_draw, " ", font, stroke_width=0) + 4)

    # Group prepared (word, color) tokens into lines fitting max_line_w.
    lines: list[list[tuple[str, tuple[int, int, int], int]]] = []
    current_line: list[tuple[str, tuple[int, int, int], int]] = []
    current_w = 0

    for text, color in prepared:
        word_w = _measure_text_width(dummy_draw, text, font, stroke_width=stroke)
        added_w = word_w if not current_line else space_w + word_w
        if not current_line or current_w + added_w <= max_line_w:
            current_line.append((text, color, word_w))
            current_w += added_w
        else:
            lines.append(current_line)
            current_line = [(text, color, word_w)]
            current_w = word_w

    if current_line:
        lines.append(current_line)

    ref_box = dummy_draw.textbbox((0, 0), "Ay", font=font, stroke_width=stroke)
    line_height = (ref_box[3] - ref_box[1]) + 14

    line_total_widths = [
        sum(item[2] for item in line) + space_w * max(0, len(line) - 1)
        for line in lines
    ]

    pad = 24
    patch_w = max(line_total_widths) + 2 * pad
    patch_h = line_height * len(lines) + 2 * pad

    patch_img = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(patch_img)

    cur_y = pad - ref_box[1]
    for line, total_w in zip(lines, line_total_widths):
        cur_x = (patch_w - total_w) // 2
        for text, color, word_w in line:
            # Soft drop shadow + crisp dark outline + bright fill.
            draw.text(
                (cur_x + 3, cur_y + 5),
                text,
                font=font,
                fill=(0, 0, 0, 175),
                stroke_width=stroke,
                stroke_fill=(0, 0, 0, 175),
            )
            draw.text(
                (cur_x, cur_y),
                text,
                font=font,
                fill=(*color, 255),
                stroke_width=stroke,
                stroke_fill=(*config.SUBTITLE_OUTLINE_COLOR, 255),
            )
            cur_x += word_w + space_w
        cur_y += line_height

    scale = _pop_scale_factor(timestamp - float(subtitle.get("start", 0.0)))
    if abs(scale - 1.0) > 0.01:
        scaled_w = max(2, int(round(patch_w * scale)))
        scaled_h = max(2, int(round(patch_h * scale)))
        patch_img = patch_img.resize((scaled_w, scaled_h), resample=Image.Resampling.BICUBIC)

    _alpha_composite_rgba_onto_bgr(
        canvas,
        np.array(patch_img),
        center_x=config.CANVAS_WIDTH // 2,
        center_y=config.SUBTITLE_CENTER_Y,
    )


# ============================================================
# FFMPEG HELPERS & SINGLE-PASS PIPE RENDERER
# ============================================================

def _check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg was not found in PATH.")


def _has_audio_stream(video_path: Path) -> bool:
    """
    Check if the source video contains at least one audio stream.
    """
    if shutil.which("ffprobe") is None:
        return True

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    return bool(probe.stdout.strip())


def _build_ffmpeg_pipe_command(
    source_video: Path,
    output_path: Path,
    fps: float,
    has_audio: bool,
) -> list[str]:
    command = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{config.CANVAS_WIDTH}x{config.CANVAS_HEIGHT}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
    ]

    if has_audio:
        command.extend(["-map", "1:a:0?"])

    command.extend(
        [
            "-c:v",
            config.VIDEO_CODEC,
            "-preset",
            config.VIDEO_PRESET,
            "-crf",
            str(config.VIDEO_CRF),
            "-pix_fmt",
            "yuv420p",
        ]
    )

    if has_audio:
        if config.AUDIO_LOUDNORM:
            command.extend(["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"])
        command.extend(
            [
                "-c:a",
                config.AUDIO_CODEC,
                "-b:a",
                config.AUDIO_BITRATE,
            ]
        )

    command.extend(["-shortest", "-movflags", "+faststart", str(output_path)])
    return command


# ============================================================
# FULL RENDER
# ============================================================

def render_clip(
    source_video: str | Path,
    vision_data: dict[str, Any],
    editorial_plan: dict[str, Any],
    subtitles: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """
    Render one vertical short in a single FFmpeg pass:
    blurred background + hybrid framed video + pill hook + TikTok subtitles + audio.
    """
    _check_ffmpeg()

    source_video = Path(source_video)
    output_path = Path(output_path)

    if not source_video.exists():
        raise FileNotFoundError(f"Source video not found: {source_video}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[RENDERER] Rendering: {source_video.name}")

    video_info = get_video_info(source_video)
    fps = float(video_info["fps"])
    has_audio = _has_audio_stream(source_video)

    hook_overlay = build_hook_pill_overlay(
        editorial_plan.get("hook_text", "")
    )

    command = _build_ffmpeg_pipe_command(
        source_video=source_video,
        output_path=output_path,
        fps=fps,
        has_audio=has_audio,
    )

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    stderr_chunks: list[bytes] = []

    def _drain_stderr() -> None:
        if process.stderr is not None:
            stderr_chunks.append(process.stderr.read())

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    frame_count = 0
    try:
        assert process.stdin is not None
        for frame_data in process_video_frames(
            source_video,
            vision_data,
            editorial_plan,
            video_info=video_info,
        ):
            canvas = create_blurred_canvas(frame_data["source_frame"])
            place_foreground_video(canvas, frame_data["frame"])

            if hook_overlay is not None:
                _alpha_composite_rgba_onto_bgr(
                    canvas,
                    hook_overlay,
                    center_x=config.CANVAS_WIDTH // 2,
                    center_y=config.HOOK_CENTER_Y,
                )

            timestamp = float(frame_data["timestamp"])
            active_subtitle = get_active_subtitle(subtitles, timestamp)
            draw_tiktok_subtitle(canvas, active_subtitle, timestamp)

            process.stdin.write(canvas.tobytes())
            frame_count += 1

            if frame_count % 100 == 0:
                print(f"[RENDERER] Rendered {frame_count} frames...")

    except BrokenPipeError:
        pass
    finally:
        if process.stdin is not None:
            try:
                process.stdin.close()
            except Exception:
                pass

    return_code = process.wait()
    stderr_thread.join(timeout=5.0)

    if return_code != 0:
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        raise RuntimeError(f"FFmpeg render failed (exit {return_code}):\n{stderr_text}")

    print(f"[RENDERER] Final video created ({frame_count} frames):\n{output_path}")
    return output_path


if __name__ == "__main__":
    print("[RENDERER] Module loaded successfully.")
