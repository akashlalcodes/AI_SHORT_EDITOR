from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp

import config


# ============================================================
# MEDIAPIPE
# ============================================================

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


# ============================================================
# LANDMARK INDICES
# ============================================================

NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def _landmark_visible(
    landmark: Any,
    minimum_visibility: float = config.MIN_VISIBILITY,
) -> bool:
    """
    Check whether a MediaPipe landmark is sufficiently visible.
    """
    visibility = getattr(landmark, "visibility", None)
    if visibility is None:
        return True
    return float(visibility) >= minimum_visibility


def _get_landmark(
    landmarks: list[Any],
    index: int,
) -> Any | None:
    """
    Safely retrieve a landmark by index.
    """
    if index < 0 or index >= len(landmarks):
        return None
    return landmarks[index]


def _calculate_person_center(
    landmarks: list[Any],
) -> tuple[float, float] | None:
    """
    Calculate a stable upper-body center using nose and shoulders,
    falling back to hips if needed.
    """
    points: list[tuple[float, float]] = []

    for index in (NOSE, LEFT_SHOULDER, RIGHT_SHOULDER):
        landmark = _get_landmark(landmarks, index)
        if landmark is not None and _landmark_visible(landmark):
            points.append((float(landmark.x), float(landmark.y)))

    if not points:
        for index in (LEFT_HIP, RIGHT_HIP):
            landmark = _get_landmark(landmarks, index)
            if landmark is not None and _landmark_visible(landmark):
                points.append((float(landmark.x), float(landmark.y)))

    if not points:
        return None

    x = sum(point[0] for point in points) / len(points)
    y = sum(point[1] for point in points) / len(points)
    return max(0.0, min(1.0, x)), max(0.0, min(1.0, y))


def _calculate_bounding_box(
    landmarks: list[Any],
) -> dict[str, float] | None:
    """
    Calculate a normalized bounding box around visible body landmarks.
    """
    points: list[tuple[float, float]] = []

    for index in (NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP):
        landmark = _get_landmark(landmarks, index)
        if landmark is not None and _landmark_visible(landmark):
            points.append((float(landmark.x), float(landmark.y)))

    if not points:
        return None

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]

    return {
        "left": max(0.0, min(xs)),
        "top": max(0.0, min(ys)),
        "right": min(1.0, max(xs)),
        "bottom": min(1.0, max(ys)),
    }


def _calculate_body_size(
    bounding_box: dict[str, float] | None,
) -> float:
    """
    Calculate approximate normalized body area.
    """
    if bounding_box is None:
        return 0.0

    width = max(0.0, bounding_box["right"] - bounding_box["left"])
    height = max(0.0, bounding_box["bottom"] - bounding_box["top"])
    return width * height


def _build_person_data(
    landmarks: list[Any],
    person_id: int,
) -> dict[str, Any] | None:
    """
    Convert MediaPipe landmarks into a normalized dictionary.
    """
    center = _calculate_person_center(landmarks)
    if center is None:
        return None

    bounding_box = _calculate_bounding_box(landmarks)

    return {
        "id": person_id,
        "center": {
            "x": center[0],
            "y": center[1],
        },
        "bounding_box": bounding_box,
        "size": _calculate_body_size(bounding_box),
    }


# ============================================================
# PERSISTENT PERSON TRACKING
# ============================================================

class _SimplePersonTracker:
    """
    Keep person IDs consistent across sampled frames using
    horizontal proximity so IDs do not randomly swap.
    """

    def __init__(self, max_match_distance: float = 0.22) -> None:
        self._last_positions: dict[int, float] = {}
        self._next_id = 1
        self._max_distance = max_match_distance

    def assign_ids(
        self,
        raw_people: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not raw_people:
            return []

        # Sort left-to-right on the very first frame for deterministic IDs.
        if not self._last_positions:
            ordered = sorted(raw_people, key=lambda p: p["center"]["x"])
            for person in ordered:
                person["id"] = self._next_id
                self._last_positions[self._next_id] = person["center"]["x"]
                self._next_id += 1
            return ordered

        used_ids: set[int] = set()
        assigned: list[dict[str, Any]] = []

        # Greedy nearest-neighbor matching on normalized X position.
        pairs: list[tuple[float, int, int]] = []
        for idx, person in enumerate(raw_people):
            px = person["center"]["x"]
            for known_id, kx in self._last_positions.items():
                dist = abs(px - kx)
                if dist <= self._max_distance:
                    pairs.append((dist, idx, known_id))

        pairs.sort(key=lambda item: item[0])
        matched_indices: set[int] = set()

        for _, idx, known_id in pairs:
            if idx in matched_indices or known_id in used_ids:
                continue
            raw_people[idx]["id"] = known_id
            self._last_positions[known_id] = raw_people[idx]["center"]["x"]
            matched_indices.add(idx)
            used_ids.add(known_id)

        # Assign new IDs to unmatched detections.
        for idx, person in enumerate(raw_people):
            if idx not in matched_indices:
                person["id"] = self._next_id
                self._last_positions[self._next_id] = person["center"]["x"]
                self._next_id += 1
            assigned.append(person)

        assigned.sort(key=lambda p: p["id"])
        return assigned


# ============================================================
# POSE LANDMARKER
# ============================================================

def create_pose_landmarker() -> PoseLandmarker:
    """
    Create the MediaPipe Pose Landmarker.
    """
    model_path = Path(config.POSE_MODEL_PATH)

    if not model_path.exists():
        raise FileNotFoundError(
            "MediaPipe pose model not found.\n"
            f"Expected location:\n{model_path}\n\n"
            "Place pose_landmarker_lite.task inside the models folder."
        )

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=config.MAX_DETECTED_PEOPLE,
        min_pose_detection_confidence=config.MIN_VISIBILITY,
        min_pose_presence_confidence=config.MIN_VISIBILITY,
        min_tracking_confidence=config.MIN_VISIBILITY,
    )

    return PoseLandmarker.create_from_options(options)


# ============================================================
# SINGLE FRAME ANALYSIS
# ============================================================

def analyze_frame(
    frame,
    landmarker: PoseLandmarker,
    timestamp_ms: int,
    tracker: _SimplePersonTracker | None = None,
) -> dict[str, Any]:
    """
    Analyze one OpenCV frame and return normalized people positions.
    Downscales large frames before inference for faster processing.
    """
    height, width = frame.shape[:2]
    max_width = config.VISION_INFERENCE_MAX_WIDTH

    if width > max_width > 0:
        scale = max_width / float(width)
        small_frame = cv2.resize(
            frame,
            (max_width, max(2, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small_frame = frame

    rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    people: list[dict[str, Any]] = []
    for person_index, pose_landmarks in enumerate(result.pose_landmarks):
        person = _build_person_data(pose_landmarks, person_index + 1)
        if person is not None:
            people.append(person)

    if tracker is not None:
        people = tracker.assign_ids(people)

    return {
        "timestamp": timestamp_ms / 1000.0,
        "people": people,
        "person_count": len(people),
    }


# ============================================================
# VIDEO ANALYSIS
# ============================================================

def analyze_video(
    video_path: str | Path,
    sample_every_n_frames: int = config.VISION_SAMPLE_EVERY_N_FRAMES,
) -> dict[str, Any]:
    """
    Analyze sampled frames across a video and store exact frame indices
    alongside timestamps for framing lookup.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    print(f"[VISION] Analyzing: {video_path.name}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = config.TARGET_FPS

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if frame_count > 0 else 0.0

    frames: list[dict[str, Any]] = []
    tracker = _SimplePersonTracker()

    with create_pose_landmarker() as landmarker:
        frame_index = 0
        last_ts_ms = -1

        while True:
            success, frame = capture.read()
            if not success:
                break

            if frame_index % sample_every_n_frames == 0:
                timestamp_ms = int(round((frame_index / fps) * 1000.0))
                if timestamp_ms <= last_ts_ms:
                    timestamp_ms = last_ts_ms + 1
                last_ts_ms = timestamp_ms

                frame_data = analyze_frame(
                    frame,
                    landmarker,
                    timestamp_ms,
                    tracker=tracker,
                )
                frame_data["frame_index"] = frame_index
                frames.append(frame_data)

            frame_index += 1

    capture.release()

    maximum_people = max((f["person_count"] for f in frames), default=0)
    total_frames_with_people = sum(1 for f in frames if f["person_count"] > 0)

    result = {
        "video": str(video_path),
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "duration": duration,
        "sample_every_n_frames": sample_every_n_frames,
        "maximum_people_detected": maximum_people,
        "frames_with_people": total_frames_with_people,
        "frames_analyzed": len(frames),
        "frames": frames,
    }

    print(
        "[VISION] Complete — "
        f"{len(frames)} frames analyzed, "
        f"maximum {maximum_people} people detected."
    )
    return result


# ============================================================
# SIMPLE SUMMARY
# ============================================================

def summarize_vision(
    vision_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Produce a compact visual summary for the AI analyzer.
    """
    frames = vision_data.get("frames", [])

    if not frames:
        return {
            "maximum_people_detected": 0,
            "average_people_visible": 0.0,
            "single_person_frames": 0,
            "multi_person_frames": 0,
            "frames_analyzed": 0,
        }

    counts = [frame.get("person_count", 0) for frame in frames]
    single_person_frames = sum(1 for count in counts if count == 1)
    multi_person_frames = sum(1 for count in counts if count >= 2)
    average_people = sum(counts) / len(counts)

    return {
        "maximum_people_detected": max(counts),
        "average_people_visible": round(average_people, 2),
        "single_person_frames": single_person_frames,
        "multi_person_frames": multi_person_frames,
        "frames_analyzed": len(frames),
    }


if __name__ == "__main__":
    print("[VISION] Module loaded successfully.")
    test_video = config.INPUT_DIR / "test.mp4"
    if test_video.exists():
        data = analyze_video(test_video)
        print("\n========== VISION SUMMARY ==========")
        print(summarize_vision(data))
