"""
Orchestrates one full conversation turn:
  LLM (Groq) → TTS (XTTS / pyttsx3) → Lip-sync (Wav2Lip / ffmpeg)
"""

from __future__ import annotations

from typing import Any

from pipeline.llm_brain import chat_with_twin
from pipeline.clone_voice import text_to_speech
from pipeline.lip_sync import generate_lip_sync_video


def run_turn(
    user_message: str,
    twin_name: str,
    twin_personality: str,
    face_path: str,
    voice_path: str,
    chat_history: list[dict[str, str]],
    api_key: str,
    model: str = "llama-3.3-70b-versatile",
    status_callback=None,
) -> dict[str, Any]:
    """
    Run one full conversation turn.

    Args:
        user_message: The user's text input.
        twin_name: Name of the digital twin.
        twin_personality: Personality description.
        face_path: Path to the processed face image.
        voice_path: Path to the cloned voice WAV sample.
        chat_history: Existing conversation history.
        api_key: Groq API key.
        model: Groq model identifier.
        status_callback: Optional callable(str) for status messages.

    Returns:
        {
          "success": True,
          "response_text": str,
          "video_path": str,
          "updated_history": list,
          "tts_engine": str,
          "video_engine": str,
          "warnings": list[str],
        }
        or {"success": False, "error": str}
    """
    warnings: list[str] = []

    def _status(msg: str):
        if status_callback:
            status_callback(msg)

    # ── Step 1: LLM ──────────────────────────────────────────────────────────
    _status("Thinking...")
    llm_result = chat_with_twin(
        user_message=user_message,
        twin_name=twin_name,
        twin_personality=twin_personality,
        chat_history=chat_history,
        api_key=api_key,
        model=model,
    )
    if not llm_result["success"]:
        return {"success": False, "error": f"LLM failed: {llm_result['error']}"}

    response_text = llm_result["response"]
    updated_history = llm_result["updated_history"]

    # ── Step 2: TTS ───────────────────────────────────────────────────────────
    _status("Synthesising voice...")
    tts_result = text_to_speech(
        text=response_text,
        speaker_wav=voice_path,
    )
    if not tts_result["success"]:
        return {
            "success": False,
            "error": f"TTS failed: {tts_result['error']}",
        }

    audio_path = tts_result["audio_path"]
    tts_engine = tts_result.get("engine", "unknown")
    if "fallback_reason" in tts_result:
        warnings.append(f"TTS fallback ({tts_engine}): {tts_result['fallback_reason']}")

    # ── Step 3: Lip-sync ──────────────────────────────────────────────────────
    _status("Animating face...")
    video_result = generate_lip_sync_video(
        face_path=face_path,
        audio_path=audio_path,
    )
    if not video_result["success"]:
        return {
            "success": False,
            "error": f"Video generation failed: {video_result['error']}",
        }

    video_path = video_result["video_path"]
    video_engine = video_result.get("engine", "unknown")
    if "fallback_reason" in video_result:
        warnings.append(f"Video fallback ({video_engine}): {video_result['fallback_reason']}")

    return {
        "success": True,
        "response_text": response_text,
        "video_path": video_path,
        "updated_history": updated_history,
        "tts_engine": tts_engine,
        "video_engine": video_engine,
        "warnings": warnings,
    }
