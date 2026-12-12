from __future__ import annotations

from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
MODELS_DIR = BASE_DIR / "models"
TEMP_DIR = BASE_DIR / "temp"

POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"


# ============================================================
# OUTPUT & ENCODING SETTINGS
# ============================================================

CANVAS_WIDTH = 1080
CANVAS_HEIGHT = 1920

TARGET_FPS = 30.0

VIDEO_CODEC = "libx264"
VIDEO_CRF = 20
VIDEO_PRESET = "medium"

AUDIO_CODEC = "aac"
AUDIO_BITRATE = "192k"
AUDIO_LOUDNORM = True

OUTPUT_SUFFIX = "_rendered"
OUTPUT_EXTENSION = ".mp4"
SAVE_DEBUG_FILES = True


# ============================================================
# CANVAS & BLURRED BACKGROUND LAYOUT
# ============================================================

# Vertical center of the main video window inside the 1080x1920 canvas.
# Leaving room above for the pill hook and below for subtitles + platform UI.
VIDEO_CENTER_Y = 910
VIDEO_MAX_HEIGHT = 1350

# Blurred background settings (downscaled first for speed & smooth blur).
BLUR_DOWNSCALE_WIDTH = 135
BLUR_DOWNSCALE_HEIGHT = 240
BLUR_KERNEL_SIZE = 31
BLUR_BRIGHTNESS = 0.45

# Subtle border around the sharp center video over the blurred backdrop.
VIDEO_BORDER_THICKNESS = 2
VIDEO_BORDER_COLOR = (255, 255, 255)


# ============================================================
# HOOK PILL SETTINGS (TOP BLUR AREA)
# ============================================================

HOOK_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\impact.ttf",
]

HOOK_FONT_SIZE = 46
HOOK_MAX_LENGTH = 70
HOOK_MARGIN_X = 90
HOOK_CENTER_Y = 225

HOOK_PILL_COLOR = (255, 255, 255)
HOOK_TEXT_COLOR = (18, 18, 18)
HOOK_PILL_PAD_X = 36
HOOK_PILL_PAD_Y = 20
HOOK_PILL_RADIUS = 28


# ============================================================
# TIKTOK-STYLE SUBTITLES
# ============================================================

SUBTITLE_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\impact.ttf",
]

SUBTITLE_FONT_SIZE = 74
SUBTITLE_MAX_WORDS = 3
SUBTITLE_MIN_WORDS = 2

SUBTITLE_OUTLINE_WIDTH = 6
SUBTITLE_MARGIN_X = 90
SUBTITLE_CENTER_Y = 1380

# Colors in RGB for Pillow rendering.
SUBTITLE_TEXT_COLOR = (255, 255, 255)
SUBTITLE_OUTLINE_COLOR = (0, 0, 0)
SUBTITLE_ACTIVE_COLOR = (255, 230, 0)
SUBTITLE_EMPHASIS_COLOR = (57, 255, 20)

SUBTITLE_POP_DURATION = 0.09
SUBTITLE_POP_SCALE = 1.14
SUBTITLE_UPPERCASE = False


# ============================================================
# VISION & HYBRID FRAMING
# ============================================================

VISION_SAMPLE_EVERY_N_FRAMES = 3
VISION_INFERENCE_MAX_WIDTH = 640

MAX_DETECTED_PEOPLE = 5
MIN_VISIBILITY = 0.50

# Zoomed mode uses 1:1 square (set 0.8 for 4:5) when 1-2 people fit comfortably.
ZOOM_ASPECT_RATIO = 1.0
SUBJECT_FIT_PADDING = 0.14
MAX_ZOOM_PEOPLE = 2

# Anti-jitter mode switching (hysteresis + cooldown + smooth zoom easing).
MODE_CONFIRM_FRAMES = 18
MODE_MIN_HOLD_FRAMES = 45
ZOOM_TRANSITION_ALPHA = 0.12

# Horizontal camera smoothing inside zoomed mode.
MAX_LOST_FRAMES = 30
CAMERA_ALPHA = 0.075
FAST_CAMERA_ALPHA = 0.13
LARGE_MOVEMENT_THRESHOLD = 220
MAX_CAMERA_STEP = 12
CAMERA_DEAD_ZONE = 65
MOVEMENT_CONFIRM_FRAMES = 10


# ============================================================
# WHISPER
# ============================================================

WHISPER_MODEL = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
WHISPER_LANGUAGE = None


# ============================================================
# GEMINI
# ============================================================

GEMINI_MODEL = "gemini-3.6-flash"


# ============================================================
# SUPPORTED INPUT FILES
# ============================================================

SUPPORTED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
}


# ============================================================
# HELPER
# ============================================================

def ensure_directories() -> None:
    """
    Create required project directories if they do not exist.
    """
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
