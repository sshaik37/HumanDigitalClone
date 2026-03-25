"""Lip-sync video generation via Wav2Lip, with ffmpeg static-video fallback."""

from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

OUTPUT_DIR = Path("output")
MODELS_DIR = Path("models")
WAV2LIP_DIR = MODELS_DIR / "Wav2Lip"
WAV2LIP_CHECKPOINT = MODELS_DIR / "wav2lip_gan.pth"


def _wav2lip_available() -> bool:
    inference_script = WAV2LIP_DIR / "inference.py"
    return inference_script.exists() and WAV2LIP_CHECKPOINT.exists()


def _run_wav2lip(face_path: str, audio_path: str, out_path: str) -> dict[str, Any]:
    """Run Wav2Lip inference.py as a subprocess."""
    if not shutil.which("ffmpeg"):
        return {"success": False, "error": "ffmpeg required but not found."}

    inference_script = str(WAV2LIP_DIR / "inference.py")
    cmd = [
        "python",
        inference_script,
        "--checkpoint_path", str(WAV2LIP_CHECKPOINT),
        "--face", face_path,
        "--audio", audio_path,
        "--outfile", out_path,
        "--nosmooth",
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(WAV2LIP_DIR),
        )
        if result.returncode != 0:
            stderr_snippet = result.stderr[-800:] if result.stderr else "no stderr"
            return {"success": False, "error": f"Wav2Lip exited {result.returncode}: {stderr_snippet}"}
        if not Path(out_path).exists():
            return {"success": False, "error": "Wav2Lip ran but output file not created."}
        return {"success": True, "video_path": out_path, "engine": "wav2lip"}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "Wav2Lip timed out (>5 min)."}
    except Exception as e:
        return {"success": False, "error": str(e)}


def _ffmpeg_static_fallback(face_path: str, audio_path: str, out_path: str) -> dict[str, Any]:
    """
    Create a video by looping the face image for the duration of the audio.
    No lip sync — just a static talking head placeholder.
    """
    if not shutil.which("ffmpeg"):
        return {"success": False, "error": "ffmpeg not found. Install ffmpeg and add to PATH."}

    # Get audio duration
    probe_cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        audio_path,
    ]
    try:
        probe = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=30)
        duration = float(probe.stdout.strip()) if probe.stdout.strip() else 5.0
    except Exception:
        duration = 5.0

    cmd = [
        "ffmpeg", "-y",
        "-loop", "1",
        "-i", face_path,
        "-i", audio_path,
        "-c:v", "libx264",
        "-tune", "stillimage",
        "-c:a", "aac",
        "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-shortest",
        "-t", str(duration + 0.5),
        out_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            return {"success": False, "error": result.stderr[-500:]}
        return {"success": True, "video_path": out_path, "engine": "ffmpeg_static"}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "ffmpeg timed out building static video."}
    except Exception as e:
        return {"success": False, "error": str(e)}


def generate_lip_sync_video(
    face_path: str,
    audio_path: str,
    out_path: str | None = None,
) -> dict[str, Any]:
    """
    Generate a lip-synced video of the face speaking the audio.

    Tries Wav2Lip first; falls back to an ffmpeg static video.

    Args:
        face_path: Path to face image (jpg/png) or video.
        audio_path: Path to speech audio (wav/mp3).
        out_path: Destination mp4. Auto-generated if None.

    Returns:
        {"success": True, "video_path": str, "engine": str}
        or {"success": False, "error": str}
    """
    OUTPUT_DIR.mkdir(exist_ok=True)

    if out_path is None:
        out_path = str(OUTPUT_DIR / f"response_{uuid.uuid4().hex[:8]}.mp4")

    if not Path(face_path).exists():
        return {"success": False, "error": f"Face file not found: {face_path}"}
    if not Path(audio_path).exists():
        return {"success": False, "error": f"Audio file not found: {audio_path}"}

    # Try Wav2Lip
    if _wav2lip_available():
        result = _run_wav2lip(face_path, audio_path, out_path)
        if result["success"]:
            return result
        # Fall through with a note
        fallback_reason = result.get("error", "Wav2Lip failed")
    else:
        fallback_reason = "Wav2Lip not installed (models/Wav2Lip/inference.py or models/wav2lip_gan.pth missing)"

    # ffmpeg static fallback
    fb = _ffmpeg_static_fallback(face_path, audio_path, out_path)
    if fb["success"]:
        fb["fallback_reason"] = fallback_reason
        return fb

    return {
        "success": False,
        "error": (
            f"All video engines failed.\n"
            f"Wav2Lip: {fallback_reason}\n"
            f"ffmpeg: {fb.get('error', 'unknown')}"
        ),
    }
