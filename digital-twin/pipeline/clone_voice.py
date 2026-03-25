"""Voice cloning via Coqui XTTS v2 with pyttsx3 fallback."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

OUTPUT_DIR = Path("output")

# Cached TTS model — loaded once per process
_xtts_model = None
_xtts_available: bool | None = None  # None = not yet checked


def _check_xtts() -> bool:
    global _xtts_available
    if _xtts_available is not None:
        return _xtts_available
    try:
        from TTS.api import TTS  # type: ignore  # noqa: F401
        _xtts_available = True
    except ImportError:
        _xtts_available = False
    return _xtts_available


def _load_xtts():
    global _xtts_model
    if _xtts_model is not None:
        return _xtts_model
    from TTS.api import TTS  # type: ignore
    _xtts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    return _xtts_model


def _tts_xtts(text: str, speaker_wav: str, out_path: str) -> dict[str, Any]:
    try:
        model = _load_xtts()
        model.tts_to_file(
            text=text,
            speaker_wav=speaker_wav,
            language="en",
            file_path=out_path,
        )
        return {"success": True, "audio_path": out_path, "engine": "xtts"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def _tts_pyttsx3(text: str, out_path: str) -> dict[str, Any]:
    try:
        import pyttsx3  # type: ignore
        engine = pyttsx3.init()
        engine.setProperty("rate", 160)
        engine.save_to_file(text, out_path)
        engine.runAndWait()
        return {"success": True, "audio_path": out_path, "engine": "pyttsx3"}
    except Exception as e:
        return {"success": False, "error": f"pyttsx3 fallback failed: {e}"}


def text_to_speech(
    text: str,
    speaker_wav: str | None = None,
    out_path: str | None = None,
) -> dict[str, Any]:
    """
    Convert text to speech.

    Tries XTTS v2 first (requires speaker_wav for voice cloning).
    Falls back to pyttsx3 if XTTS is unavailable or fails.

    Args:
        text: The text to synthesize.
        speaker_wav: Path to a WAV file with the speaker's voice (for cloning).
        out_path: Destination WAV file path. Auto-generated if None.

    Returns:
        {"success": True, "audio_path": str, "engine": "xtts"|"pyttsx3"}
        or {"success": False, "error": str}
    """
    OUTPUT_DIR.mkdir(exist_ok=True)

    if not text or not text.strip():
        return {"success": False, "error": "No text provided for TTS."}

    if out_path is None:
        out_path = str(OUTPUT_DIR / f"tts_{uuid.uuid4().hex[:8]}.wav")

    # Attempt XTTS v2 if speaker wav is provided and library is available
    if speaker_wav and Path(speaker_wav).exists() and _check_xtts():
        result = _tts_xtts(text, speaker_wav, out_path)
        if result["success"]:
            return result
        # XTTS failed — fall through to pyttsx3
        fallback_reason = result.get("error", "XTTS failed")
    else:
        fallback_reason = "XTTS not available or no speaker wav" if not _check_xtts() else "No speaker wav"

    # pyttsx3 fallback
    pyttsx_result = _tts_pyttsx3(text, out_path)
    if pyttsx_result["success"]:
        pyttsx_result["fallback_reason"] = fallback_reason
        return pyttsx_result

    return {
        "success": False,
        "error": f"All TTS engines failed. XTTS: {fallback_reason}. pyttsx3: {pyttsx_result.get('error', 'unknown')}",
    }
