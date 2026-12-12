from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

import config


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class HybridCameraState:
    """
    Smooth virtual-camera state supporting hybrid transitions between
    zoomed (1:1 / 4:5) framing and full-frame (16:9) wide framing.
    """

    mode: str  # "zoom" or "full"
    center_x: float
    target_x: float
    crop_width: float

    lost_frames: int = 0
    movement_frames: int = 0
    hold_frames: int = 0
    pending_mode: str | None = None
    pending_frames: int = 0


@dataclass
class CropWindow:
    """
    Horizontal crop window in source-video pixel coordinates.
    """

    left: int
    right: int
    width: int


# ============================================================
# VIDEO INFORMATION
# ============================================================

def get_video_info(video_path: str | Path) -> dict[str, Any]:
    """
    Read basic metadata from a video file.
    """
    video_path = Path(video_path)
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()

    if fps <= 0:
        fps = config.TARGET_FPS

    duration = frame_count / fps if frame_count > 0 else 0.0

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "duration": duration,
    }


# ============================================================
# CROP & DISPLAY SIZE CALCULATIONS
# ============================================================

def calculate_zoom_crop_width(
    source_width: int,
    source_height: int,
    zoom_aspect_ratio: float = config.ZOOM_ASPECT_RATIO,
) -> int:
    """
    Calculate the source crop width for zoomed mode (e.g. 1:1 or 4:5).
    """
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Source dimensions must be positive.")

    crop_width = int(round(source_height * zoom_aspect_ratio))
    crop_width = min(crop_width, source_width)
    return max(crop_width, 2)


def calculate_display_size(
    crop_width: int,
    source_height: int,
    max_width: int = config.CANVAS_WIDTH,
    max_height: int = config.VIDEO_MAX_HEIGHT,
) -> tuple[int, int]:
    """
    Compute distortion-free display dimensions inside the portrait canvas.
    """
    aspect = crop_width / float(source_height)
    display_w = max_width
    display_h = int(round(display_w / aspect))

    if display_h > max_height:
        display_h = max_height
        display_w = int(round(display_h * aspect))

    # Keep dimensions even for H.264 compatibility.
    display_w = max(2, display_w - (display_w % 2))
    display_h = max(2, display_h - (display_h % 2))
    return display_w, display_h


def clamp_camera_center(
    center_x: float,
    source_width: int,
    crop_width: float,
) -> float:
    """
    Keep the virtual camera window inside the source video bounds.
    """
    half_crop = crop_width / 2.0
    minimum = half_crop
    maximum = source_width - half_crop

    if maximum < minimum:
        return source_width / 2.0

    return max(minimum, min(center_x, maximum))


def make_crop_window(
    center_x: float,
    source_width: int,
    crop_width: int,
) -> CropWindow:
    """
    Convert a camera center and width into an integer horizontal crop window.
    """
    crop_width = max(2, min(source_width, int(crop_width)))
    center_x = clamp_camera_center(center_x, source_width, crop_width)

    left = int(round(center_x - crop_width / 2.0))
    right = left + crop_width

    if left < 0:
        left = 0
        right = crop_width
    if right > source_width:
        right = source_width
        left = source_width - crop_width

    left = max(0, left)
    right = min(source_width, right)

    return CropWindow(left=left, right=right, width=right - left)


# ============================================================
# PERSON BOUNDS & HYBRID MODE DECISION
# ============================================================

def _person_x_span(
    person: dict[str, Any],
    source_width: int,
) -> tuple[float, float, float] | None:
    """
    Extract (left_px, center_px, right_px) for a detected person.
    """
    center = person.get("center")
    if not isinstance(center, dict) or center.get("x") is None:
        return None

    try:
        cx_norm = float(center["x"])
    except (TypeError, ValueError):
        return None

    if not 0.0 <= cx_norm <= 1.0:
        return None

    center_px = cx_norm * source_width
    bbox = person.get("bounding_box")

    if isinstance(bbox, dict) and bbox.get("left") is not None and bbox.get("right") is not None:
        try:
            left_px = max(0.0, float(bbox["left"]) * source_width)
            right_px = min(float(source_width), float(bbox["right"]) * source_width)
            if right_px >= left_px:
                return left_px, center_px, right_px
        except (TypeError, ValueError):
            pass

    return center_px, center_px, center_px


def evaluate_frame_intent(
    frame_data: dict[str, Any] | None,
    source_width: int,
    zoom_crop_width: int,
    editorial_plan: dict[str, Any],
) -> tuple[str | None, float | None]:
    """
    Decide whether the current frame should be in 'zoom' (1:1 / 4:5) or
    'full' (entire source width fitted) mode, and where the target X should be.

    Rules:
    - If source is already narrower/equal to zoom_crop_width -> always 'full'.
    - If 1-2 people fit comfortably inside zoom_crop_width (with padding) -> 'zoom'.
    - If 3+ people, OR people are spread too wide for zoom_crop_width -> 'full'.
    - If 0 people detected -> return (None, None) so the caller can hold/gracefully fall back.
    """
    if source_width <= zoom_crop_width:
        return "full", source_width / 2.0

    if not frame_data:
        return None, None

    people = frame_data.get("people", [])
    if not people:
        return None, None

    spans: list[tuple[float, float, float]] = []
    for person in people:
        span = _person_x_span(person, source_width)
        if span is not None:
            spans.append(span)

    if not spans:
        return None, None

    # Too many people -> show the full frame so everyone stays visible.
    if len(spans) > config.MAX_ZOOM_PEOPLE:
        return "full", source_width / 2.0

    group_left = min(s[0] for s in spans)
    group_right = max(s[2] for s in spans)
    padding_px = zoom_crop_width * config.SUBJECT_FIT_PADDING
    needed_width = (group_right - group_left) + (2.0 * padding_px)

    if needed_width > zoom_crop_width:
        return "full", source_width / 2.0

    # 1 or 2 people fit comfortably inside the zoomed window.
    if len(spans) == 1:
        target_x = spans[0][1]
    else:
        target_x = (group_left + group_right) / 2.0

    # Respect editorial preference only if it narrows safely, never cutting people off.
    _ = editorial_plan
    return "zoom", target_x


# ============================================================
# CAMERA UPDATE & SMOOTHING
# ============================================================

def initialize_hybrid_camera(
    source_width: int,
    zoom_crop_width: int,
    first_frame_data: dict[str, Any] | None,
    editorial_plan: dict[str, Any],
) -> HybridCameraState:
    """
    Initialize the hybrid camera from the first available vision detection.
    """
    mode, target_x = evaluate_frame_intent(
        first_frame_data,
        source_width,
        zoom_crop_width,
        editorial_plan,
    )

    if mode is None:
        mode = "full" if source_width <= zoom_crop_width else "zoom"
        target_x = source_width / 2.0

    initial_crop = (
        float(zoom_crop_width) if mode == "zoom" else float(source_width)
    )
    center_x = clamp_camera_center(
        target_x if target_x is not None else source_width / 2.0,
        source_width,
        initial_crop,
    )

    return HybridCameraState(
        mode=mode,
        center_x=center_x,
        target_x=center_x,
        crop_width=initial_crop,
    )


def update_hybrid_camera(
    state: HybridCameraState,
    desired_mode: str | None,
    desired_target_x: float | None,
    source_width: int,
    zoom_crop_width: int,
) -> HybridCameraState:
    """
    Update mode, zoom width, and horizontal camera position smoothly without jitter.
    """
    state.hold_frames += 1

    # Handle frames with no detected people.
    if desired_mode is None or desired_target_x is None:
        state.lost_frames += 1
        if state.lost_frames >= config.MAX_LOST_FRAMES and state.mode != "full":
            desired_mode = "full"
            desired_target_x = source_width / 2.0
        else:
            # Smooth any active zoom transition while holding current position.
            target_crop = (
                float(zoom_crop_width) if state.mode == "zoom" else float(source_width)
            )
            state.crop_width += (target_crop - state.crop_width) * config.ZOOM_TRANSITION_ALPHA
            return state
    else:
        state.lost_frames = 0

    # Hysteresis + cooldown before switching between "zoom" and "full".
    if desired_mode != state.mode:
        if state.pending_mode == desired_mode:
            state.pending_frames += 1
        else:
            state.pending_mode = desired_mode
            state.pending_frames = 1

        if (
            state.hold_frames >= config.MODE_MIN_HOLD_FRAMES
            and state.pending_frames >= config.MODE_CONFIRM_FRAMES
        ):
            state.mode = desired_mode
            state.hold_frames = 0
            state.pending_mode = None
            state.pending_frames = 0
            state.movement_frames = 0
    else:
        state.pending_mode = None
        state.pending_frames = 0

    # Ease crop width smoothly toward the active mode's target width.
    target_crop_width = (
        float(zoom_crop_width) if state.mode == "zoom" else float(source_width)
    )
    if abs(target_crop_width - state.crop_width) <= 1.0:
        state.crop_width = target_crop_width
    else:
        state.crop_width += (
            (target_crop_width - state.crop_width) * config.ZOOM_TRANSITION_ALPHA
        )

    # Smooth horizontal tracking.
    effective_target_x = (
        source_width / 2.0 if state.mode == "full" else desired_target_x
    )
    effective_target_x = clamp_camera_center(
        effective_target_x,
        source_width,
        state.crop_width,
    )

    difference = effective_target_x - state.center_x

    if state.mode == "zoom":
        if abs(difference) <= config.CAMERA_DEAD_ZONE:
            state.movement_frames = 0
            state.target_x = state.center_x
            state.center_x = clamp_camera_center(
                state.center_x,
                source_width,
                state.crop_width,
            )
            return state

        if abs(difference) >= config.LARGE_MOVEMENT_THRESHOLD:
            state.movement_frames += 1
            if state.movement_frames < config.MOVEMENT_CONFIRM_FRAMES:
                return state
            alpha = config.FAST_CAMERA_ALPHA
        else:
            state.movement_frames = 0
            alpha = config.CAMERA_ALPHA
    else:
        alpha = config.ZOOM_TRANSITION_ALPHA

    movement = difference * alpha
    if state.mode == "zoom":
        movement = max(-config.MAX_CAMERA_STEP, min(config.MAX_CAMERA_STEP, movement))

    state.center_x = clamp_camera_center(
        state.center_x + movement,
        source_width,
        state.crop_width,
    )
    state.target_x = effective_target_x
    return state


# ============================================================
# FRAME PROCESSING
# ============================================================

def crop_frame(
    frame,
    camera_center_x: float,
    crop_width: int,
):
    """
    Horizontally crop a frame around camera_center_x.
    """
    source_height, source_width = frame.shape[:2]
    crop = make_crop_window(camera_center_x, source_width, crop_width)
    return frame[0:source_height, crop.left:crop.right]


def process_video_frames(
    video_path: str | Path,
    vision_data: dict[str, Any],
    editorial_plan: dict[str, Any],
    video_info: dict[str, Any] | None = None,
):
    """
    Yield framed video frames along with the original full frame (for blurred background).
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    info = video_info or get_video_info(video_path)
    source_width = info["width"]
    source_height = info["height"]
    fps = info["fps"]

    if source_width <= 0 or source_height <= 0:
        raise RuntimeError("Invalid source-video dimensions.")

    zoom_crop_width = calculate_zoom_crop_width(
        source_width,
        source_height,
        config.ZOOM_ASPECT_RATIO,
    )

    frames = vision_data.get("frames", []) or []
    vision_index: dict[int, dict[str, Any]] = {}
    for frame_data in frames:
        if "frame_index" in frame_data:
            idx = int(frame_data["frame_index"])
        else:
            idx = int(round(float(frame_data.get("timestamp", 0.0)) * fps))
        vision_index[idx] = frame_data

    first_frame_data = frames[0] if frames else None
    camera_state = initialize_hybrid_camera(
        source_width,
        zoom_crop_width,
        first_frame_data,
        editorial_plan,
    )

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_index = 0
    last_vision_data: dict[str, Any] | None = None

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            if frame_index in vision_index:
                last_vision_data = vision_index[frame_index]

            desired_mode, desired_target_x = evaluate_frame_intent(
                last_vision_data,
                source_width,
                zoom_crop_width,
                editorial_plan,
            )

            camera_state = update_hybrid_camera(
                camera_state,
                desired_mode,
                desired_target_x,
                source_width,
                zoom_crop_width,
            )

            crop_w_int = max(
                2,
                min(source_width, int(round(camera_state.crop_width))),
            )
            cropped = crop_frame(frame, camera_state.center_x, crop_w_int)
            display_w, display_h = calculate_display_size(crop_w_int, source_height)
            foreground_frame = cv2.resize(
                cropped,
                (display_w, display_h),
                interpolation=cv2.INTER_AREA,
            )

            yield {
                "source_frame": frame,
                "frame": foreground_frame,
                "frame_index": frame_index,
                "timestamp": frame_index / fps,
                "camera_center_x": camera_state.center_x,
                "mode": camera_state.mode,
                "crop_width": crop_w_int,
            }

            frame_index += 1
    finally:
        capture.release()


if __name__ == "__main__":
    print("[FRAMING] Hybrid framing engine loaded successfully.")
