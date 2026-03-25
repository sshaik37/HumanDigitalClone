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
    return (WAV2LIP_DIR / "inference.py").exists() and WAV2LIP_CHECKPOINT.exists()


def _run_wav2lip(face_path: str, audio_path: str, out_path: str) -> dict[str, Any]:
    if not shutil.which("ffmpeg"):
        return {"success": False, "error": "ffmpeg required but not found."}
    cmd = [
        "python", str(WAV2LIP_DIR / "inference.py"),
        "--checkpoint_path", str(WAV2LIP_CHECKPOINT),
        "--face", face_path,
        "--audio", audio_path,
        "--outfile", out_path,
        "--nosmooth",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=300, cwd=str(WAV2LIP_DIR))
        if result.returncode != 0:
            return {"success": False, "error": result.stderr[-800:]}
        if not Path(out_path).exists():
            return {"success": False, "error": "Wav2Lip ran but output file not created."}
        return {"success": True, "video_path": out_path, "audio_path": audio_path,
                "engine": "wav2lip"}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "Wav2Lip timed out (>5 min)."}
    except Exception as e:
        return {"success": False, "error": str(e)}


def _ffmpeg_static_fallback(face_path: str, audio_path: str, out_path: str) -> dict[str, Any]:
    """Loop the face image for the audio duration — static talking head."""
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
        "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-shortest",
        "-t", str(duration + 0.5),
        out_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            return {"success": False, "error": result.stderr[-500:]}
        return {"success": True, "video_path": out_path, "audio_path": audio_path,
                "engine": "ffmpeg_static"}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "ffmpeg timed out building static video."}
    except Exception as e:
        return {"success": False, "error": str(e)}


def create_idle_loop(face_path: str, duration: int = 4) -> dict[str, Any]:
    """
    Create a short looping 'idle' video from the face image (silent, no audio).
    Used to show the twin 'waiting' between turns.
    Returns {"success": True, "video_path": str} or {"success": False, "error": str}
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    if not shutil.which("ffmpeg"):
        return {"success": False, "error": "ffmpeg not found"}
    out_path = str(OUTPUT_DIR / "idle_loop.mp4")
    cmd = [
        "ffmpeg", "-y",
        "-loop", "1",
        "-i", face_path,
        "-c:v", "libx264",
        "-tune", "stillimage",
        "-pix_fmt", "yuv420p",
        "-t", str(duration),
        "-vf", "scale=512:512:force_original_aspect_ratio=decrease,pad=512:512:(ow-iw)/2:(oh-ih)/2",
        out_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            return {"success": False, "error": result.stderr[-400:]}
        return {"success": True, "video_path": out_path}
    except Exception as e:
        return {"success": False, "error": str(e)}


def generate_lip_sync_video(
    face_path: str,
    audio_path: str,
    out_path: str | None = None,
) -> dict[str, Any]:
    """
    Generate a lip-synced video of the face speaking the audio.
    Tries Wav2Lip first; falls back to ffmpeg static video.

    Returns:
        {"success": True, "video_path": str, "audio_path": str, "engine": str}
        or {"success": False, "error": str}
    """
    OUTPUT_DIR.mkdir(exist_ok=True)

    if out_path is None:
        out_path = str(OUTPUT_DIR / f"response_{uuid.uuid4().hex[:8]}.mp4")

    if not Path(face_path).exists():
        return {"success": False, "error": f"Face file not found: {face_path}"}
    if not Path(audio_path).exists():
        return {"success": False, "error": f"Audio file not found: {audio_path}"}

    if _wav2lip_available():
        result = _run_wav2lip(face_path, audio_path, out_path)
        if result["success"]:
            return result
        fallback_reason = result.get("error", "Wav2Lip failed")
    else:
        fallback_reason = ("Wav2Lip not installed — "
                           "models/Wav2Lip/inference.py or models/wav2lip_gan.pth missing")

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
