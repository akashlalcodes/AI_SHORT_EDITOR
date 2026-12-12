from __future__ import annotations

from typing import Any

import config


# ============================================================
# TEXT HELPERS
# ============================================================

def _clean_word(word: str) -> str:
    """
    Clean whitespace from an individual transcript word.
    """
    return " ".join(str(word).split()).strip()


def _normalize_emphasis_tokens(
    emphasis_words: list[str] | None,
) -> set[str]:
    """
    Convert emphasis words or short phrases into normalized single-word tokens
    so multi-word items like 'bird brain' highlight both words cleanly.
    """
    if not emphasis_words:
        return set()

    result: set[str] = set()
    for phrase in emphasis_words:
        for token in _clean_word(phrase).split():
            cleaned = token.strip(".,!?;:\"'()[]{}").lower()
            if cleaned:
                result.add(cleaned)

    return result


# ============================================================
# WORD EXTRACTION
# ============================================================

def extract_words(
    transcript: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Extract word-level timestamps from the transcript.
    Falls back to uniform timing across the segment if word timestamps are missing.
    """
    words: list[dict[str, Any]] = []

    for segment in transcript.get("segments", []):
        segment_start = float(segment.get("start", 0.0))
        segment_end = float(segment.get("end", segment_start))
        segment_words = segment.get("words", [])

        valid_word_timestamps = bool(segment_words) and all(
            word.get("start") is not None and word.get("end") is not None
            for word in segment_words
        )

        if valid_word_timestamps:
            for word in segment_words:
                text = _clean_word(word.get("word", ""))
                if not text:
                    continue

                start = float(word["start"])
                end = max(start, float(word["end"]))
                words.append({"word": text, "start": start, "end": end})
            continue

        text = str(segment.get("text", "")).strip()
        fallback_words = text.split()
        if not fallback_words:
            continue

        duration = max(0.0, segment_end - segment_start)
        word_duration = duration / len(fallback_words) if duration > 0 else 0.0

        for index, raw_word in enumerate(fallback_words):
            cleaned = _clean_word(raw_word)
            if not cleaned:
                continue

            start = segment_start + index * word_duration
            end = start + word_duration
            words.append({"word": cleaned, "start": start, "end": end})

    return words


# ============================================================
# SENTENCE / PAUSE DETECTION
# ============================================================

def _ends_sentence(word: str) -> bool:
    """
    Determine whether a word ends a sentence (ignoring trailing quotes/brackets).
    """
    stripped = word.rstrip().rstrip("\"'”’)]}")
    if not stripped:
        return False
    return stripped[-1] in ".!?"


def _has_large_pause(
    previous_word: dict[str, Any],
    current_word: dict[str, Any],
    pause_threshold: float = 0.45,
) -> bool:
    """
    Detect a meaningful pause between words.
    """
    return float(current_word["start"]) - float(previous_word["end"]) >= pause_threshold


# ============================================================
# CHUNKING
# ============================================================

def _build_chunk(words: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Build a subtitle chunk from individual words.
    """
    text = " ".join(w["word"] for w in words if w.get("word")).strip()
    return {
        "start": float(words[0]["start"]),
        "end": float(words[-1]["end"]),
        "text": text,
        "words": [dict(w) for w in words],
    }


def _merge_tiny_chunks(
    chunks: list[dict[str, Any]],
    min_words: int,
    max_words: int,
) -> list[dict[str, Any]]:
    """
    Merge tiny mid-sentence orphan chunks without crossing sentence boundaries
    or large pauses.
    """
    if len(chunks) <= 1 or min_words <= 1:
        return chunks

    result: list[dict[str, Any]] = []
    index = 0

    while index < len(chunks):
        current = chunks[index]
        current_words = current.get("words", [])

        if len(current_words) < min_words:
            last_word_text = current_words[-1].get("word", "") if current_words else ""

            # Try merging forward if current chunk did not end a sentence.
            if index + 1 < len(chunks) and not _ends_sentence(last_word_text):
                following = chunks[index + 1]
                following_words = following.get("words", [])
                if (
                    len(current_words) + len(following_words) <= max_words
                    and following_words
                    and not _has_large_pause(current_words[-1], following_words[0])
                ):
                    result.append(_build_chunk(current_words + following_words))
                    index += 2
                    continue

            # Otherwise try merging backward into previous chunk if it fits.
            if result:
                prev_words = result[-1].get("words", [])
                prev_last_text = prev_words[-1].get("word", "") if prev_words else ""
                if (
                    not _ends_sentence(prev_last_text)
                    and len(prev_words) + len(current_words) <= max_words
                    and current_words
                    and not _has_large_pause(prev_words[-1], current_words[0])
                ):
                    result[-1] = _build_chunk(prev_words + current_words)
                    index += 1
                    continue

        result.append(current)
        index += 1

    return result


def create_subtitle_chunks(
    words: list[dict[str, Any]],
    max_words: int = config.SUBTITLE_MAX_WORDS,
    min_words: int = config.SUBTITLE_MIN_WORDS,
) -> list[dict[str, Any]]:
    """
    Group words into snappy 2-3 word TikTok-style chunks.
    """
    if not words:
        return []

    max_words = max(1, int(max_words))
    min_words = max(1, min(int(min_words), max_words))

    chunks: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []

    for word in words:
        # Break before adding a word if there was a clear speech pause.
        if current and _has_large_pause(current[-1], word):
            chunks.append(_build_chunk(current))
            current = []

        current.append(word)

        should_break = (
            _ends_sentence(str(word.get("word", "")))
            or len(current) >= max_words
        )

        if should_break:
            chunks.append(_build_chunk(current))
            current = []

    if current:
        chunks.append(_build_chunk(current))

    return _merge_tiny_chunks(chunks, min_words, max_words)


# ============================================================
# EMPHASIS
# ============================================================

def apply_emphasis(
    chunks: list[dict[str, Any]],
    emphasis_words: list[str] | None,
) -> list[dict[str, Any]]:
    """
    Mark individual subtitle words that should receive emphasis highlighting.
    """
    emphasis_set = _normalize_emphasis_tokens(emphasis_words)

    for chunk in chunks:
        for word in chunk.get("words", []):
            cleaned = _clean_word(word.get("word", ""))
            normalized = cleaned.strip(".,!?;:\"'()[]{}").lower()
            word["emphasis"] = normalized in emphasis_set

    return chunks


# ============================================================
# PUBLIC SUBTITLE GENERATOR
# ============================================================

def generate_subtitles(
    transcript: dict[str, Any],
    emphasis_words: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Generate the final subtitle chunk structure with word timings and emphasis.
    """
    words = extract_words(transcript)
    if not words:
        print("[SUBTITLES] No timestamped speech found.")
        return []

    chunks = create_subtitle_chunks(
        words,
        max_words=config.SUBTITLE_MAX_WORDS,
        min_words=config.SUBTITLE_MIN_WORDS,
    )
    chunks = apply_emphasis(chunks, emphasis_words)

    print(f"[SUBTITLES] Created {len(chunks)} subtitle chunks.")
    return chunks


# ============================================================
# OPTIONAL SRT EXPORT
# ============================================================

def _format_srt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total_ms = int(round(seconds * 1000))
    hours = total_ms // 3_600_000
    remaining = total_ms % 3_600_000
    minutes = remaining // 60_000
    remaining %= 60_000
    secs = remaining // 1_000
    ms = remaining % 1_000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def subtitles_to_srt(subtitles: list[dict[str, Any]]) -> str:
    """
    Convert subtitle chunks into standard SRT format (utility export).
    """
    lines: list[str] = []
    for index, subtitle in enumerate(subtitles, start=1):
        text = str(subtitle.get("text", "")).strip()
        if not text:
            continue
        start = _format_srt_time(subtitle["start"])
        end = _format_srt_time(subtitle["end"])
        lines.extend([str(index), f"{start} --> {end}", text, ""])
    return "\n".join(lines)


if __name__ == "__main__":
    sample = {
        "text": "I thought you were actually going to do it.",
        "segments": [
            {
                "start": 0.0,
                "end": 2.7,
                "text": "I thought you were actually going to do it.",
                "words": [
                    {"word": "I", "start": 0.0, "end": 0.2},
                    {"word": "thought", "start": 0.2, "end": 0.6},
                    {"word": "you", "start": 0.6, "end": 0.8},
                    {"word": "were", "start": 0.8, "end": 1.0},
                    {"word": "actually", "start": 1.0, "end": 1.5},
                    {"word": "going", "start": 1.5, "end": 1.8},
                    {"word": "to", "start": 1.8, "end": 2.0},
                    {"word": "do", "start": 2.0, "end": 2.3},
                    {"word": "it.", "start": 2.3, "end": 2.7},
                ],
            }
        ],
    }
    subs = generate_subtitles(sample, emphasis_words=["actually", "do"])
    for sub in subs:
        print(f"{sub['start']:.2f}-{sub['end']:.2f}: {sub['text']} -> {sub['words']}")
