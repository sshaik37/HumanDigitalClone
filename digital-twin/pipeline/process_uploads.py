"""
Process user-uploaded photo + voice/video sample.

Steps:
1. Detect & crop face from photo using OpenCV haarcascade.
2. Extract audio from video sample (if video uploaded).
3. Normalize audio with ffmpeg loudnorm.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

from pipeline.utils import extract_audio_from_video, normalize_audio

UPLOADS_DIR = Path("uploads")
OUTPUT_DIR = Path("output")

# Padding multiplier around detected face bounding box
FACE_PAD = 0.30


def _crop_face(image_path: str, out_path: str) -> dict[str, Any]:
    """
    Detect the largest face in image_path and save a padded crop to out_path.
    Falls back to returning the original image if no face detected or OpenCV missing.
    """
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        img = cv2.imread(image_path)
        if img is None:
            return {"success": False, "error": f"Cannot read image: {image_path}"}

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Try the built-in haarcascade
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

        if len(faces) == 0:
            # No face detected — use full image
            shutil.copy(image_path, out_path)
            return {"success": True, "face_path": out_path, "face_detected": False}

        # Pick the largest face
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])

        H, W = img.shape[:2]
        pad_x = int(w * FACE_PAD)
        pad_y = int(h * FACE_PAD)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(W, x + w + pad_x)
        y2 = min(H, y + h + pad_y)

        crop = img[y1:y2, x1:x2]
        # Resize to a standard size for Wav2Lip
        crop_resized = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(out_path, crop_resized)

        return {"success": True, "face_path": out_path, "face_detected": True}

    except ImportError:
        # OpenCV not installed — copy as-is
        shutil.copy(image_path, out_path)
        return {"success": True, "face_path": out_path, "face_detected": False, "note": "opencv-python not installed; using raw image"}
    except Exception as e:
        shutil.copy(image_path, out_path)
        return {"success": True, "face_path": out_path, "face_detected": False, "note": str(e)}


def _prepare_audio(raw_audio_or_video: str, is_video: bool) -> dict[str, Any]:
    """Extract (if video) then normalize audio."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    stem = Path(raw_audio_or_video).stem
    uid = uuid.uuid4().hex[:6]

    if is_video:
        extract_result = extract_audio_from_video(
            raw_audio_or_video,
            out_wav=str(OUTPUT_DIR / f"{stem}_{uid}_raw.wav"),
        )
        if not extract_result["success"]:
            return extract_result
        raw_wav = extract_result["audio_path"]
    else:
        raw_wav = raw_audio_or_video

    norm_result = normalize_audio(
        raw_wav,
        out_wav=str(OUTPUT_DIR / f"{stem}_{uid}_norm.wav"),
    )
    if not norm_result["success"]:
        # Normalization failed — use raw wav
        return {"success": True, "audio_path": raw_wav, "note": f"Normalization skipped: {norm_result['error']}"}

    return {"success": True, "audio_path": norm_result["audio_path"]}


def process_uploads(
    photo_path: str,
    voice_path: str,
    voice_is_video: bool = False,
    progress_callback=None,
) -> dict[str, Any]:
    """
    Full upload-processing pipeline.

    Args:
        photo_path: Path to the uploaded face photo.
        voice_path: Path to the uploaded voice sample (audio or video).
        voice_is_video: True if voice_path is a video container.
        progress_callback: Optional callable(float, str) for progress reporting.

    Returns:
        {"success": True, "face_path": str, "voice_path": str}
        or {"success": False, "error": str}
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    UPLOADS_DIR.mkdir(exist_ok=True)

    def _progress(pct: float, msg: str):
        if progress_callback:
            progress_callback(pct, msg)

    _progress(0.1, "Detecting face in photo...")
    uid = uuid.uuid4().hex[:6]
    face_out = str(OUTPUT_DIR / f"face_{uid}.jpg")
    face_result = _crop_face(photo_path, face_out)
    if not face_result["success"]:
        return {"success": False, "error": f"Face processing failed: {face_result['error']}"}

    _progress(0.5, "Processing voice sample...")
    audio_result = _prepare_audio(voice_path, is_video=voice_is_video)
    if not audio_result["success"]:
        return {"success": False, "error": f"Audio processing failed: {audio_result['error']}"}

    _progress(1.0, "Twin ready!")

    return {
        "success": True,
        "face_path": face_result["face_path"],
        "voice_path": audio_result["audio_path"],
        "face_detected": face_result.get("face_detected", False),
    }
