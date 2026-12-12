from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv

import config
from transcriber import transcript_for_ai


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
_gemini_client = None


def _get_gemini_client():
    """
    Create the Gemini client only when it is actually needed.
    """
    global _gemini_client

    if _gemini_client is not None:
        return _gemini_client

    if not GEMINI_API_KEY:
        return None

    try:
        from google import genai

        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        return _gemini_client

    except Exception as exc:
        print(f"[ANALYZER] Could not initialize Gemini: {exc}")
        return None


# ============================================================
# SAFE TEXT HELPERS
# ============================================================

def _clean_hook(text: Any) -> str:
    """
    Clean and limit the generated hook text.
    """
    if not isinstance(text, str):
        return ""

    text = " ".join(text.split()).strip().strip("\"'")

    if len(text) > config.HOOK_MAX_LENGTH:
        text = text[: config.HOOK_MAX_LENGTH].rstrip()
        if " " in text:
            text = text.rsplit(" ", 1)[0]

    return text


def _normalize_framing_mode(value: Any) -> str:
    """
    Normalize the high-level framing preference.
    """
    if not isinstance(value, str):
        return "single"

    value = value.strip().lower()
    if value in {"wide", "context", "two_person", "dual"}:
        return "wide"

    return "single"


def _normalize_subject(value: Any) -> str:
    """
    Normalize the primary subject identifier.
    """
    if not isinstance(value, str):
        return "person_1"

    value = value.strip().lower()
    if value.startswith("person_") and value.split("_")[-1].isdigit():
        return value
    if value.isdigit():
        return f"person_{value}"

    return "person_1"


def _person_id_to_key(raw_id: Any) -> str | None:
    """
    Convert vision.py integer IDs (1, 2, ...) or string IDs ('person_1')
    into a consistent 'person_<n>' key.
    """
    if isinstance(raw_id, int):
        return f"person_{raw_id}"
    if isinstance(raw_id, str):
        cleaned = raw_id.strip().lower()
        if cleaned.isdigit():
            return f"person_{cleaned}"
        if cleaned.startswith("person_") and cleaned.split("_")[-1].isdigit():
            return cleaned
    return None


# ============================================================
# LOCAL FALLBACK
# ============================================================

def _local_editorial_fallback(
    transcript: dict[str, Any],
    vision_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Make a basic editorial decision without Gemini.
    """
    summary = vision_data.get("summary", {})
    maximum_people = int(summary.get("maximum_people_detected", 0))
    multi_person_frames = int(summary.get("multi_person_frames", 0))
    frames_analyzed = int(summary.get("frames_analyzed", 0))

    multi_person_ratio = (
        multi_person_frames / frames_analyzed if frames_analyzed > 0 else 0.0
    )

    if maximum_people >= 2 and multi_person_ratio >= 0.35:
        framing_mode = "wide"
    else:
        framing_mode = "single"

    person_counts: dict[str, int] = {}
    for frame in vision_data.get("frames", []):
        for person in frame.get("people", []):
            person_key = _person_id_to_key(person.get("id"))
            if person_key:
                person_counts[person_key] = person_counts.get(person_key, 0) + 1

    primary_subject = (
        max(person_counts, key=person_counts.get)
        if person_counts
        else "person_1"
    )

    return {
        "framing_mode": framing_mode,
        "primary_subject": primary_subject,
        "secondary_reaction_important": framing_mode == "wide",
        "hook_text": "",
        "subtitle_emphasis_words": [],
        "reason": "Local fallback decision based on visual person-count information.",
        "source": "local_fallback",
    }


# ============================================================
# GEMINI PROMPT
# ============================================================

def _build_prompt(
    transcript: dict[str, Any],
    vision_data: dict[str, Any],
) -> str:
    """
    Build the editorial prompt sent to Gemini.
    """
    transcript_text = transcript.get("text", "").strip()
    timestamped_transcript = transcript_for_ai(transcript)

    summary = vision_data.get("summary", {})
    maximum_people = summary.get("maximum_people_detected", 0)
    average_people = summary.get("average_people_visible", 0.0)
    single_frames = summary.get("single_person_frames", 0)
    multi_frames = summary.get("multi_person_frames", 0)

    return f"""
You are the editorial director for a short-form social-media video editor.

The supplied video is already a pre-cut short clip.
Your job is to decide the high-level framing preference, a clean top-banner hook,
and a few key words to highlight in the captions.

FRAMING RULES:
1. "single" means focus closely when one speaker carries the moment.
2. "wide" means preserve multi-person context whenever two or more people matter.
3. Our local hybrid framing engine automatically switches between a zoomed 1:1 crop
   and a full 16:9 wide frame so nobody gets cut off. You only provide the editorial intent.

HOOK RULES:
- The hook is displayed inside a clean white pill banner at the top of the video.
- Keep it short, punchy, and specific to what is actually said (max {config.HOOK_MAX_LENGTH} characters).
- Do NOT use emojis or hashtags.
- Good examples:
  "HE REALLY SAID THAT"
  "SHE THOUGHT THAT WOULD WORK"
  "WHY MOST PEOPLE QUIT TOO EARLY"
- If a hook feels forced, return an empty string "".

SUBTITLE EMPHASIS RULES:
- Pick 2 to 6 impactful single words (or short 2-word phrases) from the transcript
  that deserve green visual emphasis when spoken.
- Do not return entire sentences.

OUTPUT:
Return ONLY valid JSON with this exact structure:
{{
  "framing_mode": "single" or "wide",
  "primary_subject": "person_1" or "person_2",
  "secondary_reaction_important": true or false,
  "hook_text": "short hook or empty string",
  "subtitle_emphasis_words": ["word1", "word2"],
  "reason": "short explanation"
}}

VISUAL SUMMARY:
Maximum people detected: {maximum_people}
Average people visible: {average_people}
Frames with one person: {single_frames}
Frames with multiple people: {multi_frames}

FULL TRANSCRIPT:
{transcript_text}

TIMESTAMPED TRANSCRIPT:
{timestamped_transcript}
""".strip()


# ============================================================
# GEMINI ANALYSIS
# ============================================================

def _analyze_with_gemini(
    transcript: dict[str, Any],
    vision_data: dict[str, Any],
) -> dict[str, Any] | None:
    """
    Ask Gemini for a high-level editorial decision.
    """
    client = _get_gemini_client()
    if client is None:
        print("[ANALYZER] Gemini unavailable. Using local fallback.")
        return None

    prompt = _build_prompt(transcript, vision_data)
    print("[ANALYZER] Asking Gemini for editorial decision...")

    try:
        from google.genai import types

        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )

        text = getattr(response, "text", None)
        if not text:
            print("[ANALYZER] Gemini returned no text.")
            return None

        text = text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        data = json.loads(text)
        if not isinstance(data, dict):
            print("[ANALYZER] Gemini returned non-object JSON.")
            return None

        return data

    except Exception as exc:
        print(f"[ANALYZER] Gemini analysis failed: {exc}")
        return None


# ============================================================
# VALIDATION
# ============================================================

def _validate_editorial_plan(
    plan: dict[str, Any],
) -> dict[str, Any]:
    """
    Sanitize Gemini or fallback output so downstream modules receive predictable data.
    """
    framing_mode = _normalize_framing_mode(plan.get("framing_mode"))
    primary_subject = _normalize_subject(plan.get("primary_subject"))
    secondary_reaction_important = bool(
        plan.get("secondary_reaction_important", False)
    )
    hook_text = _clean_hook(plan.get("hook_text", ""))

    emphasis = plan.get("subtitle_emphasis_words", [])
    if not isinstance(emphasis, list):
        emphasis = []

    cleaned_emphasis: list[str] = []
    for word in emphasis:
        if not isinstance(word, str):
            continue
        word = word.strip()
        if word and len(word) <= 40:
            cleaned_emphasis.append(word)

    cleaned_emphasis = list(dict.fromkeys(cleaned_emphasis))

    reason = plan.get("reason", "Editorial decision generated by the analyzer.")
    if not isinstance(reason, str):
        reason = str(reason)
    reason = " ".join(reason.split()).strip() or (
        "Editorial decision generated by the analyzer."
    )

    return {
        "framing_mode": framing_mode,
        "primary_subject": primary_subject,
        "secondary_reaction_important": secondary_reaction_important,
        "hook_text": hook_text,
        "subtitle_emphasis_words": cleaned_emphasis,
        "reason": reason,
        "source": plan.get("source", "gemini"),
    }


# ============================================================
# PUBLIC ANALYZER
# ============================================================

def analyze_clip(
    transcript: dict[str, Any],
    vision_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Analyze one pre-cut short clip and return a validated editorial plan.
    """
    print("[ANALYZER] Starting editorial analysis...")

    if "summary" not in vision_data:
        try:
            from vision import summarize_vision

            vision_data = dict(vision_data)
            vision_data["summary"] = summarize_vision(vision_data)
        except Exception as exc:
            print(f"[ANALYZER] Could not create visual summary: {exc}")
            vision_data = dict(vision_data)
            vision_data["summary"] = {}

    gemini_plan = _analyze_with_gemini(transcript, vision_data)
    if gemini_plan is not None:
        gemini_plan["source"] = "gemini"
        result = _validate_editorial_plan(gemini_plan)
        print("[ANALYZER] Editorial decision generated by Gemini.")
        return result

    fallback_plan = _local_editorial_fallback(transcript, vision_data)
    result = _validate_editorial_plan(fallback_plan)
    print("[ANALYZER] Editorial decision generated locally.")
    return result


if __name__ == "__main__":
    print("[ANALYZER] Module loaded successfully.")
    test_transcript = {
        "text": "I thought you were actually going to do it.",
        "segments": [
            {
                "start": 0.0,
                "end": 2.5,
                "text": "I thought you were actually going to do it.",
                "words": [],
            }
        ],
    }
    test_vision = {
        "summary": {
            "maximum_people_detected": 2,
            "average_people_visible": 1.8,
            "single_person_frames": 2,
            "multi_person_frames": 8,
            "frames_analyzed": 10,
        },
        "frames": [
            {"people": [{"id": 2}]},
            {"people": [{"id": 2}]},
        ],
    }
    print(json.dumps(analyze_clip(test_transcript, test_vision), indent=2))
