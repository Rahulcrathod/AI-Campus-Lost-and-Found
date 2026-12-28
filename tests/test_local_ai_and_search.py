"""Mocked & unit tests for local SigLIP 2 matching, photo/text search, fallback labeling, and RBAC.

NOTE: These tests use a deterministic MOCKED encoder (FakeSigLIP2Encoder) to verify
ranking math, embedding caching, privacy boundaries, fallback transparency, and RBAC
WITHOUT downloading or running the real pretrained SigLIP 2 model weights.
Real pretrained model inference is tested separately in test_local_ai_real_inference.py.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
from PIL import Image

from src.config import SCORE_DISCLAIMER
from src.db import connect, init_db
from src.local_ai import LocalAIUnavailableError, cosine_similarity, similarity_to_score
from src.matching import run_local_siglip2_match, search_found_items_multimodal
from src.security import UploadValidationError, validate_and_load_query_image
from src.seed import seed_database
from src.services import (
    AuthorizationError,
    admin_decide_claim,
    authenticate_user,
    create_lost_item,
    get_latest_matches,
    list_audit_logs_admin,
    run_and_store_matches,
    search_found_items,
    submit_claim,
)


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


class FakeSigLIP2Encoder:
    """Deterministic unit-test mock mapping semantic color/item cues onto 4D unit vectors."""

    model_name = "mock/siglip2-unit-test"

    def _vec_from_rgb(self, img: Image.Image) -> np.ndarray:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        mean_rgb = arr.mean(axis=(0, 1))
        r, g, b = mean_rgb
        # Axes: [bottle/blue, glasses/brown, backpack/black, umbrella/red]
        v = np.array([b, g, max(1.0, 255.0 - arr.mean()), r], dtype=np.float32)
        return v / np.linalg.norm(v)

    def encode_image(self, image: Image.Image) -> np.ndarray:
        return self._vec_from_rgb(image)

    def encode_text(self, text: str) -> np.ndarray:
        t = text.lower()
        v = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float32)
        if any(w in t for w in ("bottle", "navy", "flask")):
            v[0] = 1.0
        elif "blue" in t and "notebook" not in t and "pen" not in t:
            v[0] = 0.85
        if any(w in t for w in ("glasses", "brown", "notebook", "teal")):
            v[1] = 1.0
        if any(w in t for w in ("backpack", "black", "bag")):
            v[2] = 1.0
        if any(w in t for w in ("umbrella", "red", "maroon", "lanyard")):
            v[3] = 1.0
        return v / np.linalg.norm(v)


@pytest.fixture()
def seeded_env(tmp_path: Path):
    db = tmp_path / "campus.db"
    uploads = tmp_path / "uploads"
    samples = tmp_path / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    color_map = {
        "water_bottle.png": (20, 45, 220),
        "glasses_case.png": (40, 210, 60),
        "black_backpack.png": (15, 15, 15),
        "earbuds_case.png": (220, 220, 220),
        "notebook_pen.png": (40, 180, 180),
        "keys_lanyard.png": (210, 35, 45),
    }
    for fname, col in color_map.items():
        (samples / fname).write_bytes(_png_bytes(col))

    init_db(db)
    seed_database(db_path=db, uploads_dir=uploads, sample_photos_dir=samples)

    return {
        "db": db,
        "uploads": uploads,
        "student": authenticate_user("student@campus.edu", "StudentPass123!", db_path=db),
        "staff": authenticate_user("staff@campus.edu", "StaffPass123!", db_path=db),
        "maya": authenticate_user("maya@campus.edu", "MayaPass123!", db_path=db),
        "admin": authenticate_user("admin@campus.edu", "AdminPass123!", db_path=db),
        "encoder": FakeSigLIP2Encoder(),
    }


def test_cosine_similarity_and_score_scaling() -> None:
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    c = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert cosine_similarity(a, b) == pytest.approx(1.0)
    assert cosine_similarity(a, c) == pytest.approx(0.0)
    assert similarity_to_score(0.95, "image_to_image") == 100
    assert similarity_to_score(0.0, "text_to_image") == 0


def test_mocked_local_siglip2_matching_and_embedding_cache(seeded_env) -> None:
    db = seeded_env["db"]
    uploads = seeded_env["uploads"]
    student = seeded_env["student"]
    encoder = seeded_env["encoder"]

    # Run using MOCKED local encoder on lost item #1 (Navy Blue Water Bottle)
    res = run_and_store_matches(
        actor_user_id=student["id"],
        lost_item_id=1,
        preferred_mode="local_siglip2",
        local_encoder=encoder,
        db_path=db,
        uploads_dir=uploads,
    )
    assert res["mode"] == "local_siglip2"
    assert res["model_name"] == "mock/siglip2-unit-test"
    assert res["is_fallback"] is False
    assert res["fallback_reason"] == ""
    assert res["disclaimer"] == SCORE_DISCLAIMER
    assert res["matches"][0]["found_item_id"] == 1
    assert res["matches"][0]["score"] >= 70

    # Verify embeddings were cached in SQLite item_embeddings table
    conn = connect(db)
    try:
        cached_count = int(
            conn.execute(
                "SELECT COUNT(*) FROM item_embeddings WHERE model_name = ?",
                (encoder.model_name,),
            ).fetchone()[0]
        )
    finally:
        conn.close()
    assert cached_count == 6


def test_mocked_multimodal_text_and_photo_search_privacy(seeded_env) -> None:
    db = seeded_env["db"]
    uploads = seeded_env["uploads"]
    student = seeded_env["student"]
    encoder = seeded_env["encoder"]

    # Text-only search (mocked encoder)
    txt_res = search_found_items(
        actor_user_id=student["id"],
        query_text="navy blue water bottle",
        preferred_mode="local_siglip2",
        local_encoder=encoder,
        db_path=db,
        uploads_dir=uploads,
    )
    assert txt_res["mode"] == "local_siglip2"
    assert txt_res["is_fallback"] is False
    assert txt_res["query_modality"] == "text"
    assert txt_res["disclaimer"] == SCORE_DISCLAIMER
    assert txt_res["results"][0]["found_item_id"] == 1

    # Strict privacy check: zero personal contact fields exposed in search results
    forbidden_keys = {
        "finder_id", "finder_name", "finder_email", "optional_message",
        "private_identifying_detail", "reporter_email", "password_hash",
    }
    for row in txt_res["results"]:
        assert forbidden_keys.isdisjoint(row.keys())

    # Photo-only search (mocked encoder) using a bright blue query image
    blue_png = _png_bytes((15, 35, 235))
    img_res = search_found_items(
        actor_user_id=student["id"],
        query_image_bytes=blue_png,
        query_image_filename="lost_bottle.png",
        preferred_mode="local_siglip2",
        local_encoder=encoder,
        db_path=db,
        uploads_dir=uploads,
    )
    assert img_res["mode"] == "local_siglip2"
    assert img_res["query_modality"] == "image"
    assert img_res["results"][0]["found_item_id"] == 1
    assert img_res["results"][0]["raw_similarity"] is not None

    # Combined text + photo search
    combo_res = search_found_items(
        actor_user_id=student["id"],
        query_text="black backpack",
        query_image_bytes=_png_bytes((12, 12, 12)),
        query_image_filename="lost_bag.png",
        preferred_mode="local_siglip2",
        local_encoder=encoder,
        db_path=db,
        uploads_dir=uploads,
    )
    assert combo_res["query_modality"] == "text+image"
    assert combo_res["mode"] == "local_siglip2"


def test_explicit_fallback_when_local_ai_unavailable(seeded_env, monkeypatch: pytest.MonkeyPatch) -> None:
    db = seeded_env["db"]
    uploads = seeded_env["uploads"]
    student = seeded_env["student"]

    # Force local AI to report unavailable and ensure NO silent masking as AI
    def _boom():
        raise LocalAIUnavailableError("Simulated missing torch/transformers.")

    monkeypatch.setattr("src.matching.get_cached_encoder", _boom)

    # 1. Text search falls back transparently
    fb_search = search_found_items(
        actor_user_id=student["id"],
        query_text="navy blue water bottle library",
        preferred_mode="local_siglip2",
        db_path=db,
        uploads_dir=uploads,
    )
    assert fb_search["mode"] == "offline_demo"
    assert fb_search["is_fallback"] is True
    assert "Simulated missing torch/transformers" in fb_search["fallback_reason"]
    assert fb_search["results"][0]["found_item_id"] == 1

    # 2. Photo-only search MUST refuse to fake visual matches in fallback mode
    photo_fb = search_found_items(
        actor_user_id=student["id"],
        query_image_bytes=_png_bytes((20, 40, 220)),
        query_image_filename="query.png",
        preferred_mode="local_siglip2",
        db_path=db,
        uploads_dir=uploads,
    )
    assert photo_fb["mode"] == "offline_demo"
    assert photo_fb["is_fallback"] is True
    assert photo_fb["results"] == []
    assert "Photo-only visual search requires" in photo_fb["fallback_reason"]

    # 3. Matching persists is_fallback=True and fallback_reason in SQLite
    monkeypatch.setattr(
        "src.matching.get_local_ai_status",
        lambda: type("S", (), {"available": False, "reason": "PyTorch not installed."})(),
    )
    res = run_and_store_matches(
        actor_user_id=student["id"],
        lost_item_id=1,
        preferred_mode="local_siglip2",
        db_path=db,
        uploads_dir=uploads,
    )
    assert res["mode"] == "offline_demo"
    assert res["is_fallback"] is True
    assert "PyTorch not installed" in res["fallback_reason"]


def test_query_image_validation_rejects_bad_uploads() -> None:
    with pytest.raises(UploadValidationError):
        validate_and_load_query_image(b"not-an-image", "fake.png")
    with pytest.raises(UploadValidationError):
        validate_and_load_query_image(_png_bytes((10, 10, 10)), "malware.exe")


def test_rbac_and_claim_decisions_with_local_ai_match(seeded_env) -> None:
    db = seeded_env["db"]
    uploads = seeded_env["uploads"]
    student = seeded_env["student"]
    maya = seeded_env["maya"]
    staff = seeded_env["staff"]
    admin = seeded_env["admin"]
    encoder = seeded_env["encoder"]

    # Another student cannot run matching on student's lost report #1
    with pytest.raises(AuthorizationError):
        run_and_store_matches(
            maya["id"], 1, preferred_mode="local_siglip2", local_encoder=encoder, db_path=db, uploads_dir=uploads
        )

    # Matching never creates or approves a claim automatically
    run_and_store_matches(
        student["id"], 1, preferred_mode="local_siglip2", local_encoder=encoder, db_path=db, uploads_dir=uploads
    )
    claim = submit_claim(student["id"], 1, "Engraved A.R. under base", lost_item_id=1, db_path=db)
    assert claim["status"] == "pending"

    # Neither student nor staff may approve/reject
    for non_admin in (student, staff):
        with pytest.raises(AuthorizationError):
            admin_decide_claim(non_admin["id"], claim["id"], "approved", "Bypass", "Desk", db_path=db)

    # Admin approves cleanly and logs the decision
    decided = admin_decide_claim(
        admin["id"], claim["id"], "approved", "Engraving verified.", "Room 104 with ID.", db_path=db
    )
    assert decided["status"] == "approved"
    actions = {a["action"] for a in list_audit_logs_admin(admin["id"], db_path=db)}
    assert {"run_matching", "submit_claim", "approve_claim"}.issubset(actions)
