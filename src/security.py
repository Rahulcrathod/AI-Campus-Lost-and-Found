"""Security utilities: password hashing, photo upload validation, EXIF stripping, path safety."""

from __future__ import annotations

import hashlib
import hmac
import io
import os
import secrets
import uuid
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_PIL_FORMATS,
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
)

PBKDF2_ALGORITHM = "sha256"
PBKDF2_ITERATIONS = 260_000
SALT_BYTES = 16

# Protect against Pillow decompression bombs globally
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class UploadValidationError(ValueError):
    """Raised when an uploaded image fails security or format validation."""


def hash_password(password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random salt."""
    if not isinstance(password, str) or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = secrets.token_bytes(SALT_BYTES)
    derived = hashlib.pbkdf2_hmac(
        PBKDF2_ALGORITHM,
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_{PBKDF2_ALGORITHM}${PBKDF2_ITERATIONS}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored PBKDF2 hash in constant time."""
    if not isinstance(password, str) or not isinstance(stored_hash, str):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4:
        return False
    scheme, iter_str, salt_hex, expected_hex = parts
    if scheme != f"pbkdf2_{PBKDF2_ALGORITHM}":
        return False
    try:
        iterations = int(iter_str)
        if iterations < 10_000 or iterations > 2_000_000:
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(expected_hex)
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac(
        PBKDF2_ALGORITHM,
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(candidate, expected)


def sanitize_filename_extension(filename: str) -> str:
    """Extract and validate only the file extension (blocks path traversal)."""
    if not filename or not isinstance(filename, str):
        raise UploadValidationError("A valid image filename is required.")
    # Strip any directory components regardless of OS separator
    clean_name = filename.replace("\\", "/").split("/")[-1].strip()
    if not clean_name or clean_name.startswith(".") and clean_name.count(".") == 1:
        raise UploadValidationError("Invalid image filename.")
    ext = Path(clean_name).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        allowed_list = ", ".join(sorted(ALLOWED_IMAGE_EXTENSIONS))
        raise UploadValidationError(
            f"Unsupported file type '{ext or 'none'}'. Allowed types: {allowed_list}."
        )
    return ext


def _check_image_magic_bytes(data: bytes) -> bool:
    """Verify binary header matches JPEG, PNG, or WEBP signatures."""
    if len(data) < 12:
        return False
    if data.startswith(b"\xff\xd8\xff"):
        return True  # JPEG
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return True  # PNG
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return True  # WEBP
    return False


def validate_and_save_photo(
    raw_bytes: bytes,
    original_filename: str,
    uploads_dir: Path,
) -> Tuple[str, str]:
    """Validate an uploaded image, strip EXIF metadata, resize safely, and store under a UUID name.

    Returns (stored_filename, mime_type).
    """
    sanitize_filename_extension(original_filename)

    if not raw_bytes:
        raise UploadValidationError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise UploadValidationError(
            f"Image exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    if not _check_image_magic_bytes(raw_bytes):
        raise UploadValidationError(
            "File contents do not match a valid JPEG, PNG, or WEBP image."
        )

    # First pass: verify structural integrity
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                raise UploadValidationError(f"Unsupported image format detected: {fmt or 'unknown'}.")
            probe.verify()
    except UploadValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise UploadValidationError(f"Invalid or corrupted image file: {exc}") from exc

    # Second pass: decode pixels, auto-orient, strip EXIF by saving clean re-encoded image
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if width < 16 or height < 16:
                raise UploadValidationError("Image dimensions are too small (minimum 16x16 px).")
            if width * height > MAX_IMAGE_PIXELS:
                raise UploadValidationError("Image resolution exceeds safety limit.")

            if max(width, height) > MAX_IMAGE_DIMENSION:
                img.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION), Image.Resampling.LANCZOS)

            # Re-encode as clean PNG (lossless, preserves transparency, strips ALL EXIF/GPS)
            clean_img = img.convert("RGBA") if img.mode in ("RGBA", "LA", "P") else img.convert("RGB")
            if clean_img.mode == "RGBA":
                bg = Image.new("RGB", clean_img.size, (255, 255, 255))
                bg.paste(clean_img, mask=clean_img.split()[-1])
                clean_img = bg

            uploads_dir.mkdir(parents=True, exist_ok=True)
            stored_name = f"{uuid.uuid4().hex}.jpg"
            dest_path = (uploads_dir / stored_name).resolve()
            if dest_path.parent != uploads_dir.resolve():
                raise UploadValidationError("Unsafe destination path rejected.")

            # Save JPEG with no EXIF/metadata
            clean_img.save(dest_path, format="JPEG", quality=88, optimize=True)
            return stored_name, "image/jpeg"
    except UploadValidationError:
        raise
    except Exception as exc:
        raise UploadValidationError(f"Could not safely process image: {exc}") from exc


def validate_and_load_query_image(raw_bytes: bytes, original_filename: str) -> Image.Image:
    """Validate an uploaded search photo in memory, strip EXIF/metadata, and return an RGB PIL Image."""
    sanitize_filename_extension(original_filename)

    if not raw_bytes:
        raise UploadValidationError("Uploaded search image is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise UploadValidationError(
            f"Search image exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    if not _check_image_magic_bytes(raw_bytes):
        raise UploadValidationError(
            "File contents do not match a valid JPEG, PNG, or WEBP image."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                raise UploadValidationError(f"Unsupported image format detected: {fmt or 'unknown'}.")
            probe.verify()
    except UploadValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise UploadValidationError(f"Invalid or corrupted image file: {exc}") from exc

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if width < 16 or height < 16:
                raise UploadValidationError("Image dimensions are too small (minimum 16x16 px).")
            if width * height > MAX_IMAGE_PIXELS:
                raise UploadValidationError("Image resolution exceeds safety limit.")
            if max(width, height) > MAX_IMAGE_DIMENSION:
                img.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION), Image.Resampling.LANCZOS)
            if img.mode in ("RGBA", "LA", "P"):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                return bg
            return img.convert("RGB").copy()
    except UploadValidationError:
        raise
    except Exception as exc:
        raise UploadValidationError(f"Could not safely process search image: {exc}") from exc


def resolve_safe_photo_path(stored_filename: str, uploads_dir: Path) -> Path:
    """Resolve a stored photo filename safely inside uploads_dir (prevents traversal)."""
    if not stored_filename or "/" in stored_filename or "\\" in stored_filename or ".." in stored_filename:
        raise ValueError("Invalid stored photo filename.")
    root = uploads_dir.resolve()
    candidate = (root / stored_filename).resolve()
    if candidate.parent != root or not os.path.commonpath([str(root), str(candidate)]) == str(root):
        raise ValueError("Photo path escapes uploads directory.")
    return candidate
