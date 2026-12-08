"""Image validation, preprocessing, and EXIF metadata extraction module."""

import base64
import hashlib
import io
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "tiff"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_ANALYSIS_DIMENSION = 1024


def is_allowed_extension(filename: str) -> bool:
    """Return True if the filename has an allowed image extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def validate_image_upload(file_storage: Any) -> Tuple[bool, Optional[str], Optional[bytes]]:
    """Validate uploaded FileStorage for presence, extension, size, and integrity."""
    if file_storage is None or not getattr(file_storage, "filename", ""):
        return False, "No image file was provided in the upload request.", None

    filename = file_storage.filename.strip()
    if not is_allowed_extension(filename):
        allowed_list = ", ".join(sorted(ALLOWED_EXTENSIONS)).upper()
        return (
            False,
            f"Unsupported file format. Allowed formats: {allowed_list}.",
            None,
        )

    file_bytes = file_storage.read()
    if not file_bytes:
        return False, "The uploaded file is empty (0 bytes).", None

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        return (
            False,
            f"File size ({size_mb:.2f} MB) exceeds the 10 MB maximum limit.",
            None,
        )

    try:
        with Image.open(io.BytesIO(file_bytes)) as verify_img:
            verify_img.verify()
    except (UnidentifiedImageError, OSError, ValueError):
        return (
            False,
            "File content is corrupted or is not a valid digital image.",
            None,
        )

    return True, None, file_bytes


def extract_exif_metadata(pil_image: Image.Image) -> Dict[str, Any]:
    """Extract readable EXIF metadata tags and software indicators."""
    exif_summary: Dict[str, str] = {}
    has_exif = False

    try:
        raw_exif = pil_image.getexif()
        if raw_exif:
            has_exif = True
            for tag_id, value in raw_exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
                if isinstance(value, bytes):
                    try:
                        decoded = value.decode("utf-8", errors="ignore").strip("\x00 ")
                    except Exception:
                        decoded = f"<{len(value)} bytes>"
                else:
                    decoded = str(value).strip()
                if decoded and len(exif_summary) < 15:
                    exif_summary[str(tag_name)] = decoded[:120]
    except Exception:
        has_exif = False

    return {
        "has_exif": has_exif,
        "tag_count": len(exif_summary),
        "tags": exif_summary,
    }


def encode_rgb_to_base64(rgb_array: np.ndarray) -> str:
    """Encode an RGB uint8 NumPy array into a base64 PNG data URI."""
    pil_out = Image.fromarray(rgb_array.astype(np.uint8))
    buffer = io.BytesIO()
    pil_out.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def preprocess_image(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """Decode image bytes, normalize dimensions, compute hashes, and extract EXIF."""
    sha256_hash = hashlib.sha256(file_bytes).hexdigest()

    with Image.open(io.BytesIO(file_bytes)) as pil_img:
        original_format = pil_img.format or filename.rsplit(".", 1)[-1].upper()
        original_mode = pil_img.mode
        exif_info = extract_exif_metadata(pil_img)
        rgb_pil = pil_img.convert("RGB")

    orig_width, orig_height = rgb_pil.size

    # Downscale oversized dimensions while keeping aspect ratio for consistent analysis
    if max(orig_width, orig_height) > MAX_ANALYSIS_DIMENSION:
        scale = MAX_ANALYSIS_DIMENSION / float(max(orig_width, orig_height))
        new_size = (max(1, int(orig_width * scale)), max(1, int(orig_height * scale)))
        analysis_pil = rgb_pil.resize(new_size, Image.Resampling.LANCZOS)
    else:
        analysis_pil = rgb_pil

    rgb_array = np.array(analysis_pil, dtype=np.uint8)
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    gray_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)

    return {
        "filename": filename,
        "file_size_bytes": len(file_bytes),
        "file_size_kb": round(len(file_bytes) / 1024.0, 2),
        "sha256": sha256_hash,
        "original_format": original_format,
        "original_mode": original_mode,
        "original_width": orig_width,
        "original_height": orig_height,
        "analysis_width": int(rgb_array.shape[1]),
        "analysis_height": int(rgb_array.shape[0]),
        "exif": exif_info,
        "rgb_pil": analysis_pil,
        "rgb_array": rgb_array,
        "bgr_array": bgr_array,
        "gray_array": gray_array,
        "original_b64": encode_rgb_to_base64(rgb_array),
    }
