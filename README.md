# AI Short Editor

An automated Python pipeline that turns pre-cut horizontal or multi-speaker clips into upload-ready vertical (`1080x1920`) Reels, TikToks, and YouTube Shorts.

## Features

- **Batch Processing:** Automatically scans `input/` and renders each clip to `output/<name>_rendered.mp4` (skips existing outputs unless `--force` is passed).
- **Smooth Hybrid Framing:** Uses MediaPipe Pose Landmarker (`models/pose_landmarker_lite.task`) to zoom into a `1:1` crop (`1080x1080`) when 1–2 people fit comfortably, and smoothly eases out to a full `16:9` wide fit (`1080x608`) when 3+ people appear or subjects are spread apart—using confirmation frames, hold cooldowns, and eased camera motion to avoid jitter.
- **Blurred Portrait Backdrop:** Renders a darkened, blurred vertical background (`1080x1920`) derived from each frame so both `1:1` and `16:9` shots fill the screen cleanly without black bars.
- **AI Editorial Hook & Word Emphasis:** Uses Google Gemini (`gemini-3.6-flash` via `google-genai`) to generate a punchy top-banner hook and highlight keywords, with a local fallback if no API key or internet connection is available.
- **Top Pill Hook Banner:** Displays the hook inside a rounded white pill with a soft drop shadow in the top blurred region.
- **TikTok-Style Subtitles:** Extracts word-level timestamps with `faster-whisper`, groups speech into 2–3 word chunks, and renders bold outlined captions with a pop-in scale animation, yellow active-word highlighting, and green emphasis-word highlighting.
- **Single-Pass FFmpeg Render + Loudness Normalization:** Pipes frames directly to `ffmpeg` (`libx264` + `aac` + `loudnorm`) in a single pass with no lossy intermediate video files.

## Pipeline Architecture

```text
input/<clip>.mp4
  ├── 1. transcriber.py       -> Speech + word-level timestamps (faster-whisper)
  ├── 2. vision.py            -> Sampled multi-person pose tracking (MediaPipe)
  ├── 3. analyzer.py          -> Hook text + emphasis words + framing intent (Gemini / fallback)
  ├── 4. subtitle_engine.py   -> 2-3 word TikTok chunks + emphasis flags
  └── 5. renderer.py          -> Blurred backdrop + framing_engine.py + pill hook + subtitles -> FFmpeg MP4
output/<clip>_rendered.mp4
```

## Project Structure

| File | Purpose |
| --- | --- |
| `main.py` | Batch CLI entry point and 5-step pipeline orchestrator |
| `config.py` | Centralized layout, styling, framing, Whisper, and Gemini settings |
| `transcriber.py` | Word-timestamped transcription via `faster-whisper` |
| `vision.py` | Downscaled MediaPipe Pose detection with persistent cross-frame IDs |
| `analyzer.py` | Gemini editorial director + local fallback |
| `subtitle_engine.py` | 2–3 word subtitle chunking, pause detection, and emphasis tagging |
| `framing_engine.py` | Hybrid `1:1` ↔ `16:9` virtual camera with anti-jitter hysteresis |
| `renderer.py` | Blurred canvas, Pillow pill hook & pop-in captions, FFmpeg pipe |
| `models/pose_landmarker_lite.task` | MediaPipe pose landmarker model |

## Setup

### Prerequisites

- **Python 3.10+** (tested on Python 3.12)
- **FFmpeg** (and `ffprobe`) installed and available on your system `PATH`

### Installation

```powershell
# 1. Create and activate a virtual environment
python -m venv video_env
.\video_env\Scripts\Activate.ps1

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Configure your Gemini API key (optional; local fallback works without it)
copy .env.example .env
```

Edit `.env` and set your key:

```env
GEMINI_API_KEY=your_actual_key_here
```

## Usage

Place one or more video clips inside `input/` (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`), then run:

```powershell
# Process all new clips in input/
python main.py

# Re-render all clips even if outputs already exist
python main.py --force

# Process specific file(s)
python main.py input/test.mp4 --force
```

All framing, font, color, layout, and encoding options can be tuned in `config.py`.
