"""Application paths, constants, and safe OpenAI configuration resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_PHOTOS_DIR = ASSETS_DIR / "sample_photos"
DEFAULT_DB_PATH = DATA_DIR / "lost_and_found.db"

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_LOCAL_AI_MODEL = "google/siglip2-base-patch16-224"
DEFAULT_LOCAL_ONNX_REPO = "onnx-community/siglip2-base-patch16-224-ONNX"

SCORE_DISCLAIMER = (
    "Similarity scores are AI-assisted ranking suggestions only — NOT proof of ownership. "
    "A human campus administrator must verify private ownership proof before approving any claim."
)

MATCH_MODES = ("local_siglip2", "openai_live", "offline_demo")

ALLOWED_ROLES = ("student", "staff", "admin")
NON_ADMIN_ROLES = ("student", "staff")

ALLOWED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
ALLOWED_PIL_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_IMAGE_PIXELS = 16_000_000       # 16 MP decompression-bomb guard
MAX_IMAGE_DIMENSION = 1600          # Downscale stored image safely

LOST_STATUSES = ("open", "claim_pending", "returned", "closed")
FOUND_STATUSES = ("available", "claim_approved", "returned", "archived")
CLAIM_STATUSES = ("pending", "approved", "rejected", "returned")
MESSAGE_CHANNELS = ("finder", "admin")

MATCH_CONFIDENCE_THRESHOLD = 45     # Below this score => not a likely match
MAX_MATCH_RESULTS = 5


def get_local_ai_model() -> str:
    """Read configured local pretrained image-text model ID (default: SigLIP 2 Base)."""
    env_model = os.environ.get("LOCAL_AI_MODEL", "").strip()
    if env_model:
        return env_model
    secret_model = _read_streamlit_secret("LOCAL_AI_MODEL")
    if secret_model:
        return secret_model
    return DEFAULT_LOCAL_AI_MODEL


def get_db_path(explicit_path: Optional[Path | str] = None) -> Path:
    """Resolve the SQLite database path (env var overrides default)."""
    if explicit_path is not None:
        return Path(explicit_path)
    env_path = os.environ.get("CAMPUS_LAF_DB_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


def get_uploads_dir(explicit_dir: Optional[Path | str] = None) -> Path:
    """Resolve the uploads directory and ensure it exists."""
    if explicit_dir is not None:
        target = Path(explicit_dir)
    else:
        env_dir = os.environ.get("CAMPUS_LAF_UPLOADS_DIR")
        target = Path(env_dir) if env_dir else UPLOADS_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def _read_streamlit_secret(name: str) -> Optional[str]:
    """Safely read a secret from Streamlit if running inside Streamlit."""
    try:
        import streamlit as st  # Local import keeps backend CLI/tests clean

        if hasattr(st, "secrets") and name in st.secrets:
            val = str(st.secrets[name]).strip()
            if val:
                return val
    except Exception:
        # Secrets file absent or outside Streamlit runtime
        return None
    return None


def get_openai_api_key() -> Optional[str]:
    """Read OPENAI_API_KEY from environment or local Streamlit secrets."""
    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key
    secret_key = _read_streamlit_secret("OPENAI_API_KEY")
    if secret_key and secret_key != "sk-your-openai-api-key-here":
        return secret_key
    return None


def get_openai_model() -> str:
    """Read configured vision-capable OpenAI model name."""
    env_model = os.environ.get("OPENAI_MODEL", "").strip()
    if env_model:
        return env_model
    secret_model = _read_streamlit_secret("OPENAI_MODEL")
    if secret_model:
        return secret_model
    return DEFAULT_OPENAI_MODEL


def is_live_openai_configured() -> bool:
    """Return True when a non-placeholder OpenAI API key is configured."""
    return bool(get_openai_api_key())
