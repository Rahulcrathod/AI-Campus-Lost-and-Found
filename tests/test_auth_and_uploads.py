"""Tests for password hashing, authentication, registration RBAC, and photo upload validation."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from src.db import init_db
from src.security import (
    UploadValidationError,
    hash_password,
    resolve_safe_photo_path,
    validate_and_save_photo,
    verify_password,
)
from src.services import (
    AuthError,
    AuthorizationError,
    ConflictError,
    authenticate_user,
    register_user,
)


def _make_image_bytes(fmt: str = "PNG", size=(120, 90), color=(25, 80, 160)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color)
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_password_hashing_salted_and_verified() -> None:
    h1 = hash_password("SecureCampus1!")
    h2 = hash_password("SecureCampus1!")
    assert h1 != h2  # unique random salt
    assert "SecureCampus1!" not in h1
    assert h1.startswith("pbkdf2_sha256$")
    assert verify_password("SecureCampus1!", h1) is True
    assert verify_password("WrongPassword1!", h1) is False
    assert verify_password("SecureCampus1!", "malformed-hash") is False


def test_register_and_authenticate_student_and_staff(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    init_db(db)

    stu = register_user("Sam Student", "sam@campus.edu", "StudentPass123!", role="student", db_path=db)
    stf = register_user("Pat Staff", "pat@campus.edu", "StaffPass123!", role="staff", db_path=db)

    assert stu["role"] == "student"
    assert stf["role"] == "staff"
    assert "password_hash" not in stu

    authed = authenticate_user("SAM@campus.edu", "StudentPass123!", db_path=db)
    assert authed["id"] == stu["id"]

    with pytest.raises(AuthError):
        authenticate_user("sam@campus.edu", "BadPass999!", db_path=db)

    with pytest.raises(ConflictError):
        register_user("Duplicate", "sam@campus.edu", "AnotherPass123!", role="student", db_path=db)

    with pytest.raises(AuthorizationError):
        register_user("Sneaky Admin", "hacker@campus.edu", "HackerPass123!", role="admin", db_path=db)


def test_photo_upload_validation_and_exif_stripping(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"

    # Valid JPEG with synthetic EXIF metadata
    img = Image.new("RGB", (200, 150), (10, 40, 120))
    exif = img.getexif()
    exif[271] = "SecretCameraMake"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())

    stored_name, mime = validate_and_save_photo(buf.getvalue(), "../../weird/path/photo.jpg", uploads)
    assert mime == "image/jpeg"
    assert "/" not in stored_name and "\\" not in stored_name and ".." not in stored_name
    saved_path = resolve_safe_photo_path(stored_name, uploads)
    assert saved_path.exists()

    with Image.open(saved_path) as reloaded:
        assert len(reloaded.getexif()) == 0  # EXIF stripped!


def test_photo_upload_rejects_bad_files(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"

    # Unsupported extension
    with pytest.raises(UploadValidationError):
        validate_and_save_photo(_make_image_bytes("PNG"), "shell.svg", uploads)

    # Disguised text file with .jpg extension
    with pytest.raises(UploadValidationError):
        validate_and_save_photo(b"not really an image payload", "fake.jpg", uploads)

    # Empty file
    with pytest.raises(UploadValidationError):
        validate_and_save_photo(b"", "empty.png", uploads)

    # Oversized payload (> 5 MB)
    with pytest.raises(UploadValidationError):
        validate_and_save_photo(b"\x89PNG\r\n\x1a\n" + b"0" * (5 * 1024 * 1024 + 10), "big.png", uploads)

    # Path traversal blocked by resolver
    with pytest.raises(ValueError):
        resolve_safe_photo_path("../secrets.toml", uploads)
