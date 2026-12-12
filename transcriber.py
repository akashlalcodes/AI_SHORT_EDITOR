
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

import config


# ============================================================
# WHISPER MODEL
# ============================================================

_model: WhisperModel | None = None


def get_model() -> WhisperModel:
    """
    Load the Whisper model once and reuse it.

    Loading the model is expensive, so we do not want to
    reload it for every video.
    """
    global _model

    if _model is None:
        print("[TRANSCRIBER] Loading Faster-Whisper model...")

        _model = WhisperModel(
            config.WHISPER_MODEL,
            device=config.WHISPER_DEVICE,
            compute_type=config.WHISPER_COMPUTE_TYPE,
        )

        print("[TRANSCRIBER] Whisper model loaded.")

    return _model


# ============================================================
# TRANSCRIPTION
# ============================================================

def transcribe_video(video_path: str | Path) -> dict[str, Any]:
    """
    Transcribe a video and return timestamped transcript data.

    The returned structure contains:

    {
        "text": "...",
        "segments": [
            {
                "start": 0.0,
                "end": 2.5,
                "text": "...",
                "words": [
                    {
                        "word": "...",
                        "start": 0.0,
                        "end": 0.4
                    }
                ]
            }
        ]
    }
    """

    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    print(f"[TRANSCRIBER] Transcribing: {video_path.name}")

    model = get_model()

    segments, info = model.transcribe(
        str(video_path),
        language=config.WHISPER_LANGUAGE,
        word_timestamps=True,
        vad_filter=True,
    )

    transcript_segments: list[dict[str, Any]] = []
    full_text_parts: list[str] = []

    for segment in segments:
        segment_text = segment.text.strip()

        words: list[dict[str, Any]] = []

        if segment.words:
            for word in segment.words:
                words.append(
                    {
                        "word": word.word.strip(),
                        "start": float(word.start),
                        "end": float(word.end),
                    }
                )

        transcript_segments.append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment_text,
                "words": words,
            }
        )

        if segment_text:
            full_text_parts.append(segment_text)

    full_text = " ".join(full_text_parts).strip()

    detected_language = getattr(info, "language", None)

    result = {
        "text": full_text,
        "language": detected_language,
        "segments": transcript_segments,
    }

    print(
        f"[TRANSCRIBER] Complete — "
        f"{len(transcript_segments)} segments"
    )

    if not full_text:
        print("[TRANSCRIBER] No speech detected.")

    return result


# ============================================================
# SIMPLE TRANSCRIPT FORMATTER
# ============================================================

def transcript_for_ai(transcript: dict[str, Any]) -> str:
    """
    Convert structured transcript data into a compact text
    representation suitable for sending to an AI analyzer.
    """

    lines: list[str] = []

    for segment in transcript.get("segments", []):
        start = segment.get("start", 0.0)
        end = segment.get("end", 0.0)
        text = segment.get("text", "").strip()

        if not text:
            continue

        lines.append(
            f"[{start:.2f}s - {end:.2f}s] {text}"
        )

    return "\n".join(lines)


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":
    print("[TRANSCRIBER] Module loaded successfully.")

    test_video = config.INPUT_DIR / "test.mp4"

    if test_video.exists():
        print(f"[TRANSCRIBER] Found test video: {test_video.name}")

        result = transcribe_video(test_video)

        print("\n========== TRANSCRIPT ==========")
        print(result["text"])

        print("\n========== TIMESTAMPED ==========")
        print(transcript_for_ai(result))

    else:
        print(
            "[TRANSCRIBER] No test.mp4 found in input/. "
            "Module import test passed."
        )

