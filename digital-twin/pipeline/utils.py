"""Shared utility helpers for the Digital Twin pipeline."""

import os
import shutil
import subprocess
import uuid
from pathlib import Path

UPLOADS_DIR = Path("uploads")
OUTPUT_DIR = Path("output")


def ensure_dirs():
    UPLOADS_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)


def save_uploaded_file(uploaded_file, dest_dir: Path) -> dict:
    """
    Save a Streamlit UploadedFile to dest_dir.
    Returns {"success": True, "path": str} or {"success": False, "error": str}
    """
    try:
        ensure_dirs()
        dest_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(uploaded_file.name).suffix.lower()
        unique_name = f"{uuid.uuid4().hex}{suffix}"
        dest_path = dest_dir / unique_name
        with open(dest_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        return {"success": True, "path": str(dest_path)}
    except Exception as e:
        return {"success": False, "error": str(e)}


def extract_audio_from_video(video_path: str, out_wav: str | None = None) -> dict:
    """
    Extract audio track from a video file using ffmpeg.
    Returns {"success": True, "audio_path": str} or {"success": False, "error": str}
    """
    if not shutil.which("ffmpeg"):
        return {"success": False, "error": "ffmpeg not found. Install it and add to PATH."}
    try:
        if out_wav is None:
            stem = Path(video_path).stem
            out_wav = str(OUTPUT_DIR / f"{stem}_{uuid.uuid4().hex[:6]}.wav")
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "22050",
            "-ac", "1",
            out_wav,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            return {"success": False, "error": result.stderr[-500:]}
        return {"success": True, "audio_path": out_wav}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "ffmpeg timed out extracting audio."}
    except Exception as e:
        return {"success": False, "error": str(e)}


def normalize_audio(audio_path: str, out_wav: str | None = None) -> dict:
    """
    Normalize audio loudness with ffmpeg loudnorm filter.
    Returns {"success": True, "audio_path": str} or {"success": False, "error": str}
    """
    if not shutil.which("ffmpeg"):
        return {"success": False, "error": "ffmpeg not found."}
    try:
        if out_wav is None:
            stem = Path(audio_path).stem
            out_wav = str(OUTPUT_DIR / f"{stem}_norm.wav")
        cmd = [
            "ffmpeg", "-y",
            "-i", audio_path,
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar", "22050",
            "-ac", "1",
            out_wav,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            return {"success": False, "error": result.stderr[-500:]}
        return {"success": True, "audio_path": out_wav}
    except Exception as e:
        return {"success": False, "error": str(e)}


def check_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None
