"""Backend domain services with strict RBAC, parameterized SQL, audit logging, and transaction safety."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import (
    ALLOWED_ROLES,
    MESSAGE_CHANNELS,
    SCORE_DISCLAIMER,
    get_db_path,
    get_uploads_dir,
)
from src.db import connect, init_db, transaction
from src.local_ai import EmbeddingEncoder
from src.matching import (
    MatchExecutionResult,
    SearchExecutionResult,
    find_matches,
    search_found_items_multimodal,
)
from src.security import (
    hash_password,
    validate_and_load_query_image,
    validate_and_save_photo,
    verify_password,
)


class ServiceError(Exception):
    """Base error for domain validation and state conflicts."""


class AuthError(ServiceError):
    """Raised on invalid credentials or unauthenticated access."""


class AuthorizationError(PermissionError):
    """Raised when an authenticated user attempts an unauthorized action."""


class ConflictError(ServiceError):
    """Raised on duplicate approval, duplicate return, or invalid state transition."""


class NotFoundError(ServiceError):
    """Raised when a requested record does not exist."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    return dict(row) if row is not None else None


def _safe_user_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "full_name": row["full_name"],
        "email": row["email"],
        "role": row["role"],
        "created_at": row["created_at"],
    }


def _load_actor(conn: sqlite3.Connection, actor_user_id: int) -> Dict[str, Any]:
    """Always verify the actor's identity and role directly from SQLite."""
    if not isinstance(actor_user_id, int) or actor_user_id <= 0:
        raise AuthError("Authentication required.")
    row = conn.execute(
        "SELECT id, full_name, email, role, created_at FROM users WHERE id = ?",
        (actor_user_id,),
    ).fetchone()
    if row is None:
        raise AuthError("Authenticated user account was not found.")
    return _safe_user_dict(row)


def _require_admin(conn: sqlite3.Connection, actor_user_id: int) -> Dict[str, Any]:
    actor = _load_actor(conn, actor_user_id)
    if actor["role"] != "admin":
        raise AuthorizationError("Only an administrator may perform this action.")
    return actor


def _log_audit(
    conn: sqlite3.Connection,
    actor: Dict[str, Any],
    action: str,
    target_type: str,
    target_id: int,
    reason: str = "",
    details: Optional[Dict[str, Any]] = None,
) -> None:
    conn.execute(
        """
        INSERT INTO audit_logs (actor_user_id, actor_role, action, target_type, target_id, reason, details_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            actor["id"],
            actor["role"],
            action,
            target_type,
            int(target_id),
            (reason or "").strip(),
            json.dumps(details or {}, sort_keys=True),
            _utc_now_iso(),
        ),
    )


def _validate_non_empty(value: str, label: str, max_len: int = 2000) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise ServiceError(f"{label} is required.")
    if len(cleaned) > max_len:
        raise ServiceError(f"{label} must be {max_len} characters or fewer.")
    return cleaned


def _validate_iso_date(date_str: str, label: str) -> str:
    cleaned = (date_str or "").strip()[:10]
    try:
        datetime.strptime(cleaned, "%Y-%m-%d")
    except ValueError as exc:
        raise ServiceError(f"{label} must be a valid YYYY-MM-DD date.") from exc
    return cleaned


# ---------------------------------------------------------------------------
# Authentication & Users
# ---------------------------------------------------------------------------

def register_user(
    full_name: str,
    email: str,
    password: str,
    role: str = "student",
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Register a student or staff account. Admin creation is restricted to seeding/CLI."""
    init_db(db_path)
    clean_name = _validate_non_empty(full_name, "Full name", 120)
    clean_email = _validate_non_empty(email, "Email", 180).lower()
    if "@" not in clean_email or "." not in clean_email.split("@")[-1]:
        raise ServiceError("Please enter a valid campus email address.")
    if role not in ("student", "staff"):
        raise AuthorizationError("Self-registration is allowed only for student or staff accounts.")
    pw_hash = hash_password(password)
    now = _utc_now_iso()
    try:
        with transaction(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO users (full_name, email, role, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_name, clean_email, role, pw_hash, now),
            )
            row = conn.execute(
                "SELECT id, full_name, email, role, created_at FROM users WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return _safe_user_dict(row)
    except sqlite3.IntegrityError as exc:
        raise ConflictError("An account with that email already exists.") from exc


def authenticate_user(
    email: str,
    password: str,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Authenticate an account by email and password using constant-time PBKDF2 check."""
    clean_email = (email or "").strip().lower()
    if not clean_email or not password:
        raise AuthError("Email and password are required.")
    conn = connect(db_path)
    try:
        row = conn.execute(
            "SELECT id, full_name, email, role, password_hash, created_at FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()
    finally:
        conn.close()
    if row is None or not verify_password(password, row["password_hash"]):
        raise AuthError("Invalid email or password.")
    return _safe_user_dict(row)


def get_user_by_id(user_id: int, db_path: Optional[Path | str] = None) -> Optional[Dict[str, Any]]:
    conn = connect(db_path)
    try:
        row = conn.execute(
            "SELECT id, full_name, email, role, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        return _safe_user_dict(row) if row else None
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Lost & Found Reports
# ---------------------------------------------------------------------------

def create_lost_item(
    actor_user_id: int,
    item_name: str,
    description: str,
    last_seen_location: str,
    date_lost: str,
    private_identifying_detail: str,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Create a lost-item report (available to authenticated students, staff, or admin)."""
    name = _validate_non_empty(item_name, "Item name", 140)
    desc = _validate_non_empty(description, "Description", 1500)
    loc = _validate_non_empty(last_seen_location, "Last-seen location", 200)
    dt = _validate_iso_date(date_lost, "Date lost")
    secret = _validate_non_empty(private_identifying_detail, "Private identifying detail", 800)
    now = _utc_now_iso()

    with transaction(db_path) as conn:
        actor = _load_actor(conn, actor_user_id)
        cur = conn.execute(
            """
            INSERT INTO lost_items (
                reporter_id, item_name, description, last_seen_location,
                date_lost, private_identifying_detail, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'open', ?)
            """,
            (actor["id"], name, desc, loc, dt, secret, now),
        )
        new_id = int(cur.lastrowid)
        _log_audit(conn, actor, "create_lost_item", "lost_item", new_id, details={"item_name": name})
        row = conn.execute("SELECT * FROM lost_items WHERE id = ?", (new_id,)).fetchone()
        return dict(row)


def create_found_item(
    actor_user_id: int,
    item_name: str,
    description: str,
    general_location: str,
    date_found: str,
    photo_bytes: bytes,
    photo_filename: str,
    optional_message: str = "",
    db_path: Optional[Path | str] = None,
    uploads_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Validate & save photo, then record a found-item report."""
    name = _validate_non_empty(item_name, "Item name", 140)
    desc = _validate_non_empty(description, "Description", 1500)
    loc = _validate_non_empty(general_location, "General location", 200)
    dt = _validate_iso_date(date_found, "Date found")
    msg = (optional_message or "").strip()[:800]

    target_uploads = get_uploads_dir(uploads_dir)
    stored_filename, mime_type = validate_and_save_photo(photo_bytes, photo_filename, target_uploads)
    now = _utc_now_iso()

    try:
        with transaction(db_path) as conn:
            actor = _load_actor(conn, actor_user_id)
            cur = conn.execute(
                """
                INSERT INTO found_items (
                    finder_id, item_name, description, general_location,
                    date_found, optional_message, photo_filename, photo_mime_type,
                    status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'available', ?)
                """,
                (actor["id"], name, desc, loc, dt, msg, stored_filename, mime_type, now),
            )
            new_id = int(cur.lastrowid)
            _log_audit(conn, actor, "create_found_item", "found_item", new_id, details={"item_name": name})
            row = conn.execute("SELECT * FROM found_items WHERE id = ?", (new_id,)).fetchone()
            return dict(row)
    except Exception:
        # Clean up orphaned file if DB insert fails
        orphan = target_uploads / stored_filename
        if orphan.exists():
            orphan.unlink(missing_ok=True)
        raise


def list_my_lost_items(actor_user_id: int, db_path: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    conn = connect(db_path)
    try:
        actor = _load_actor(conn, actor_user_id)
        rows = conn.execute(
            """
            SELECT l.*, u.full_name AS reporter_name, u.role AS reporter_role
            FROM lost_items l
            JOIN users u ON u.id = l.reporter_id
            WHERE l.reporter_id = ?
            ORDER BY l.created_at DESC, l.id DESC
            """,
            (actor["id"],),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_lost_item(
    actor_user_id: int,
    lost_item_id: int,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Fetch a lost item enforcing privacy: only reporter or admin can see it."""
    conn = connect(db_path)
    try:
        actor = _load_actor(conn, actor_user_id)
        row = conn.execute(
            """
            SELECT l.*, u.full_name AS reporter_name, u.email AS reporter_email, u.role AS reporter_role
            FROM lost_items l
            JOIN users u ON u.id = l.reporter_id
            WHERE l.id = ?
            """,
            (lost_item_id,),
        ).fetchone()
        if row is None:
            raise NotFoundError("Lost item report not found.")
        if actor["role"] != "admin" and int(row["reporter_id"]) != actor["id"]:
            raise AuthorizationError("You do not have permission to view this lost-item report.")
        return dict(row)
    finally:
        conn.close()


def list_found_items_public(
    actor_user_id: int,
    include_returned: bool = False,
    db_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """List found items with privacy filtering (no finder email/private info exposed to peers)."""
    conn = connect(db_path)
    try:
        actor = _load_actor(conn, actor_user_id)
        if include_returned or actor["role"] == "admin":
            rows = conn.execute(
                """
                SELECT id, finder_id, item_name, description, general_location,
                       date_found, optional_message, photo_filename, photo_mime_type,
                       status, returned_at, created_at
                FROM found_items
                ORDER BY created_at DESC, id DESC
                """
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, finder_id, item_name, description, general_location,
                       date_found, optional_message, photo_filename, photo_mime_type,
                       status, returned_at, created_at
                FROM found_items
                WHERE status IN ('available', 'claim_approved')
                ORDER BY created_at DESC, id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def list_my_found_items(actor_user_id: int, db_path: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    conn = connect(db_path)
    try:
        actor = _load_actor(conn, actor_user_id)
        rows = conn.execute(
            """
            SELECT id, finder_id, item_name, description, general_location,
                   date_found, optional_message, photo_filename, photo_mime_type,
                   status, returned_at, return_notes, created_at
            FROM found_items
            WHERE finder_id = ?
            ORDER BY created_at DESC, id DESC
            """,
            (actor["id"],),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def list_all_lost_items_admin(actor_user_id: int, db_path: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    conn = connect(db_path)
    try:
        _require_admin(conn, actor_user_id)
        rows = conn.execute(
            """
            SELECT l.*, u.full_name AS reporter_name, u.email AS reporter_email, u.role AS reporter_role
            FROM lost_items l
            JOIN users u ON u.id = l.reporter_id
            ORDER BY l.created_at DESC, l.id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def list_all_found_items_admin(actor_user_id: int, db_path: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    conn = connect(db_path)
    try:
        _require_admin(conn, actor_user_id)
        rows = conn.execute(
            """
            SELECT f.*,
                   u.full_name AS finder_name,
                   u.email AS finder_email,
                   u.role AS finder_role,
                   adm.full_name AS returned_by_admin_name
            FROM found_items f
            JOIN users u ON u.id = f.finder_id
            LEFT JOIN users adm ON adm.id = f.returned_by_admin_id
            ORDER BY f.created_at DESC, f.id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# AI / Offline Demo Matching (never auto-approves claims)
# ---------------------------------------------------------------------------

def search_found_items(
    actor_user_id: int,
    query_text: str = "",
    query_image_bytes: Optional[bytes] = None,
    query_image_filename: Optional[str] = None,
    preferred_mode: str = "auto",
    top_k: int = 8,
    min_score: int = 0,
    db_path: Optional[Path | str] = None,
    uploads_dir: Optional[Path | str] = None,
    local_encoder: Optional[EmbeddingEncoder] = None,
) -> Dict[str, Any]:
    """Authenticated multimodal search over available found items (text and/or photo).

    Privacy guarantee: the SQL query selects ONLY public descriptive fields and photos;
    finder names, emails, optional notes, and private proofs are NEVER queried or returned.
    """
    if preferred_mode not in ("auto", "local_siglip2", "offline_demo"):
        raise ServiceError("Invalid search mode selected.")

    query_img = None
    if query_image_bytes is not None:
        query_img = validate_and_load_query_image(
            query_image_bytes,
            query_image_filename or "query.jpg",
        )

    conn = connect(db_path)
    try:
        actor = _load_actor(conn, actor_user_id)
        candidate_rows = conn.execute(
            """
            SELECT id, item_name, description, general_location, date_found,
                   photo_filename, photo_mime_type, status
            FROM found_items
            WHERE status = 'available'
            ORDER BY id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    candidates = [dict(r) for r in candidate_rows]
    res: SearchExecutionResult = search_found_items_multimodal(
        found_items=candidates,
        uploads_dir=get_uploads_dir(uploads_dir),
        query_text=query_text,
        query_image=query_img,
        preferred_mode=preferred_mode,  # type: ignore[arg-type]
        top_k=max(1, min(int(top_k), 25)),
        min_score=max(0, min(int(min_score), 100)),
        encoder=local_encoder,
        db_path=db_path,
    )

    if res.query_modality != "empty":
        with transaction(db_path) as conn:
            actor_tx = _load_actor(conn, actor_user_id)
            _log_audit(
                conn,
                actor_tx,
                "search_found_items",
                "found_item",
                0,
                details={
                    "modality": res.query_modality,
                    "mode": res.mode,
                    "model": res.model_name,
                    "is_fallback": res.is_fallback,
                    "result_count": len(res.results),
                },
            )

    return {
        "mode": res.mode,
        "model_name": res.model_name,
        "is_fallback": res.is_fallback,
        "fallback_reason": res.fallback_reason,
        "query_modality": res.query_modality,
        "disclaimer": res.disclaimer,
        "results": [
            {
                "found_item_id": r.found_item_id,
                "item_name": r.item_name,
                "description": r.description,
                "general_location": r.general_location,
                "date_found": r.date_found,
                "photo_filename": r.photo_filename,
                "status": r.status,
                "score": r.score,
                "confidence": r.confidence,
                "reason": r.reason,
                "raw_similarity": r.raw_similarity,
            }
            for r in res.results
        ],
    }


def run_and_store_matches(
    actor_user_id: int,
    lost_item_id: int,
    force_offline: bool = False,
    preferred_mode: str = "auto",
    local_encoder: Optional[EmbeddingEncoder] = None,
    db_path: Optional[Path | str] = None,
    uploads_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Run matching for a lost item (reporter or admin only) and persist ranked results."""
    if preferred_mode not in ("auto", "local_siglip2", "openai_live", "offline_demo"):
        raise ServiceError("Invalid matching mode selected.")

    conn = connect(db_path)
    try:
        actor = _load_actor(conn, actor_user_id)
        lost_row = conn.execute(
            "SELECT * FROM lost_items WHERE id = ?",
            (lost_item_id,),
        ).fetchone()
        if lost_row is None:
            raise NotFoundError("Lost item not found.")
        if actor["role"] != "admin" and int(lost_row["reporter_id"]) != actor["id"]:
            raise AuthorizationError("You may only run AI matching for your own lost-item reports.")

        # Only compare against unclaimed/available found items (public fields only)
        candidate_rows = conn.execute(
            """
            SELECT id, item_name, description, general_location, date_found,
                   photo_filename, photo_mime_type
            FROM found_items
            WHERE status = 'available'
            ORDER BY id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    # Pass ONLY explicitly selected public fields into the matching engine
    lost_public = {
        "item_name": lost_row["item_name"],
        "description": lost_row["description"],
        "last_seen_location": lost_row["last_seen_location"],
        "date_lost": lost_row["date_lost"],
    }
    candidates = [dict(r) for r in candidate_rows]

    result: MatchExecutionResult = find_matches(
        lost_item=lost_public,
        found_items=candidates,
        uploads_dir=get_uploads_dir(uploads_dir),
        force_offline=force_offline,
        preferred_mode=preferred_mode,  # type: ignore[arg-type]
        local_encoder=local_encoder,
        db_path=db_path,
    )

    now = _utc_now_iso()
    with transaction(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO match_runs (
                lost_item_id, requested_by_user_id, mode, model_name,
                is_fallback, fallback_reason, no_likely_matches, summary, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lost_item_id,
                actor["id"],
                result.mode,
                result.model_name,
                1 if result.is_fallback else 0,
                result.fallback_reason,
                1 if result.output.no_likely_matches else 0,
                result.output.summary,
                now,
            ),
        )
        run_id = int(cur.lastrowid)
        for rank, match in enumerate(result.output.matches, start=1):
            conn.execute(
                """
                INSERT INTO match_results (match_run_id, found_item_id, rank, score, confidence, reason)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, match.found_item_id, rank, match.score, match.confidence, match.reason),
            )
        _log_audit(
            conn,
            actor,
            "run_matching",
            "lost_item",
            lost_item_id,
            details={
                "mode": result.mode,
                "model": result.model_name,
                "is_fallback": result.is_fallback,
                "match_count": len(result.output.matches),
            },
        )

    return get_latest_matches(actor_user_id, lost_item_id, db_path=db_path)


def get_latest_matches(
    actor_user_id: int,
    lost_item_id: int,
    db_path: Optional[Path | str] = None,
) -> Optional[Dict[str, Any]]:
    conn = connect(db_path)
    try:
        actor = _load_actor(conn, actor_user_id)
        lost_row = conn.execute("SELECT reporter_id FROM lost_items WHERE id = ?", (lost_item_id,)).fetchone()
        if lost_row is None:
            raise NotFoundError("Lost item not found.")
        if actor["role"] != "admin" and int(lost_row["reporter_id"]) != actor["id"]:
            raise AuthorizationError("You do not have permission to view matches for this report.")

        run = conn.execute(
            """
            SELECT * FROM match_runs
            WHERE lost_item_id = ?
            ORDER BY id DESC LIMIT 1
            """,
            (lost_item_id,),
        ).fetchone()
        if run is None:
            return None

        items = conn.execute(
            """
            SELECT mr.rank, mr.score, mr.confidence, mr.reason, mr.found_item_id,
                   f.item_name, f.description, f.general_location, f.date_found,
                   f.photo_filename, f.photo_mime_type, f.status, f.finder_id
            FROM match_results mr
            JOIN found_items f ON f.id = mr.found_item_id
            WHERE mr.match_run_id = ?
            ORDER BY mr.rank ASC
            """,
            (run["id"],),
        ).fetchall()

        run_dict = dict(run)
        return {
            "run_id": int(run_dict["id"]),
            "lost_item_id": int(run_dict["lost_item_id"]),
            "mode": run_dict["mode"],
            "model_name": run_dict["model_name"],
            "is_fallback": bool(run_dict.get("is_fallback", run_dict["mode"] == "offline_demo")),
            "fallback_reason": str(run_dict.get("fallback_reason") or ""),
            "no_likely_matches": bool(run_dict["no_likely_matches"]),
            "summary": run_dict["summary"],
            "disclaimer": SCORE_DISCLAIMER,
            "created_at": run_dict["created_at"],
            "matches": [dict(r) for r in items],
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Claims & Admin Decisions (Strict RBAC + Duplicate Prevention)
# ---------------------------------------------------------------------------

def submit_claim(
    actor_user_id: int,
    found_item_id: int,
    identifying_detail: str,
    lost_item_id: Optional[int] = None,
    claim_message: str = "",
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Submit a pending claim. NEVER auto-approves; always waits for admin review."""
    detail = _validate_non_empty(identifying_detail, "Private identifying detail", 1000)
    msg = (claim_message or "").strip()[:1000]
    now = _utc_now_iso()

    try:
        with transaction(db_path, immediate=True) as conn:
            actor = _load_actor(conn, actor_user_id)
            found = conn.execute("SELECT * FROM found_items WHERE id = ?", (found_item_id,)).fetchone()
            if found is None:
                raise NotFoundError("Found item not found.")
            if found["status"] == "returned":
                raise ConflictError("This item has already been returned.")
            if found["status"] == "claim_approved":
                raise ConflictError("A claim for this item has already been approved.")
            if found["status"] != "available":
                raise ConflictError("This item is not currently open for claims.")

            if lost_item_id is not None:
                lost = conn.execute("SELECT reporter_id FROM lost_items WHERE id = ?", (lost_item_id,)).fetchone()
                if lost is None:
                    raise NotFoundError("Linked lost-item report not found.")
                if int(lost["reporter_id"]) != actor["id"] and actor["role"] != "admin":
                    raise AuthorizationError("You can only link your own lost-item report.")

            cur = conn.execute(
                """
                INSERT INTO claims (
                    found_item_id, lost_item_id, claimant_id, identifying_detail,
                    claim_message, status, created_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (found_item_id, lost_item_id, actor["id"], detail, msg, now),
            )
            claim_id = int(cur.lastrowid)
            if lost_item_id is not None:
                conn.execute(
                    "UPDATE lost_items SET status = 'claim_pending' WHERE id = ? AND status = 'open'",
                    (lost_item_id,),
                )
            _log_audit(
                conn,
                actor,
                "submit_claim",
                "claim",
                claim_id,
                details={"found_item_id": found_item_id, "lost_item_id": lost_item_id},
            )
            row = conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,)).fetchone()
            return dict(row)
    except sqlite3.IntegrityError as exc:
        raise ConflictError("You already have a pending claim for this item.") from exc


def list_my_claims(actor_user_id: int, db_path: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    """Return only claims submitted by the authenticated user."""
    conn = connect(db_path)
    try:
        actor = _load_actor(conn, actor_user_id)
        rows = conn.execute(
            """
            SELECT c.*,
                   f.item_name AS found_item_name,
                   f.general_location AS found_location,
                   f.date_found,
                   f.photo_filename,
                   f.status AS found_status,
                   f.finder_id,
                   adm.full_name AS decided_by_admin_name,
                   ret.full_name AS returned_by_admin_name
            FROM claims c
            JOIN found_items f ON f.id = c.found_item_id
            LEFT JOIN users adm ON adm.id = c.decided_by_admin_id
            LEFT JOIN users ret ON ret.id = c.returned_by_admin_id
            WHERE c.claimant_id = ?
            ORDER BY c.created_at DESC, c.id DESC
            """,
            (actor["id"],),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_claim_details(
    actor_user_id: int,
    claim_id: int,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Fetch a claim enforcing strict visibility: only claimant or admin can see private claim details."""
    conn = connect(db_path)
    try:
        actor = _load_actor(conn, actor_user_id)
        row = conn.execute(
            """
            SELECT c.*,
                   f.item_name AS found_item_name,
                   f.general_location AS found_location,
                   f.photo_filename,
                   f.status AS found_status,
                   u.full_name AS claimant_name,
                   u.email AS claimant_email,
                   u.role AS claimant_role,
                   adm.full_name AS decided_by_admin_name,
                   ret.full_name AS returned_by_admin_name
            FROM claims c
            JOIN found_items f ON f.id = c.found_item_id
            JOIN users u ON u.id = c.claimant_id
            LEFT JOIN users adm ON adm.id = c.decided_by_admin_id
            LEFT JOIN users ret ON ret.id = c.returned_by_admin_id
            WHERE c.id = ?
            """,
            (claim_id,),
        ).fetchone()
        if row is None:
            raise NotFoundError("Claim not found.")
        if actor["role"] != "admin" and int(row["claimant_id"]) != actor["id"]:
            raise AuthorizationError("Only the claimant and admin can view these claim details.")
        return dict(row)
    finally:
        conn.close()


def list_all_claims_admin(
    actor_user_id: int,
    status_filter: Optional[str] = None,
    db_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    conn = connect(db_path)
    try:
        _require_admin(conn, actor_user_id)
        if status_filter and status_filter != "all":
            rows = conn.execute(
                """
                SELECT c.*,
                       f.item_name AS found_item_name,
                       f.description AS found_description,
                       f.general_location AS found_location,
                       f.date_found,
                       f.photo_filename,
                       f.status AS found_status,
                       u.full_name AS claimant_name,
                       u.email AS claimant_email,
                       u.role AS claimant_role,
                       l.private_identifying_detail AS lost_private_detail,
                       adm.full_name AS decided_by_admin_name,
                       ret.full_name AS returned_by_admin_name
                FROM claims c
                JOIN found_items f ON f.id = c.found_item_id
                JOIN users u ON u.id = c.claimant_id
                LEFT JOIN lost_items l ON l.id = c.lost_item_id
                LEFT JOIN users adm ON adm.id = c.decided_by_admin_id
                LEFT JOIN users ret ON ret.id = c.returned_by_admin_id
                WHERE c.status = ?
                ORDER BY c.created_at DESC, c.id DESC
                """,
                (status_filter,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT c.*,
                       f.item_name AS found_item_name,
                       f.description AS found_description,
                       f.general_location AS found_location,
                       f.date_found,
                       f.photo_filename,
                       f.status AS found_status,
                       u.full_name AS claimant_name,
                       u.email AS claimant_email,
                       u.role AS claimant_role,
                       l.private_identifying_detail AS lost_private_detail,
                       adm.full_name AS decided_by_admin_name,
                       ret.full_name AS returned_by_admin_name
                FROM claims c
                JOIN found_items f ON f.id = c.found_item_id
                JOIN users u ON u.id = c.claimant_id
                LEFT JOIN lost_items l ON l.id = c.lost_item_id
                LEFT JOIN users adm ON adm.id = c.decided_by_admin_id
                LEFT JOIN users ret ON ret.id = c.returned_by_admin_id
                ORDER BY c.created_at DESC, c.id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def admin_decide_claim(
    actor_user_id: int,
    claim_id: int,
    decision: str,
    reason: str,
    pickup_instructions: str = "",
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Admin-only atomic approval or rejection of a pending claim with duplicate-approval guard."""
    if decision not in ("approved", "rejected"):
        raise ServiceError("Decision must be 'approved' or 'rejected'.")
    clean_reason = _validate_non_empty(reason, "Decision reason", 800)
    clean_pickup = (pickup_instructions or "").strip()[:1000]
    if decision == "approved" and not clean_pickup:
        raise ServiceError("Private pickup instructions are required when approving a claim.")
    now = _utc_now_iso()

    try:
        with transaction(db_path, immediate=True) as conn:
            actor = _require_admin(conn, actor_user_id)
            claim = conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,)).fetchone()
            if claim is None:
                raise NotFoundError("Claim not found.")
            if claim["status"] != "pending":
                raise ConflictError(
                    f"Claim #{claim_id} is already '{claim['status']}' and cannot be decided again."
                )

            found = conn.execute(
                "SELECT * FROM found_items WHERE id = ?",
                (claim["found_item_id"],),
            ).fetchone()
            if found is None:
                raise NotFoundError("Associated found item not found.")

            if decision == "approved":
                if found["status"] in ("claim_approved", "returned"):
                    raise ConflictError(
                        "Duplicate approval blocked: this item already has an approved or returned claim."
                    )
                existing = conn.execute(
                    """
                    SELECT id FROM claims
                    WHERE found_item_id = ? AND status IN ('approved', 'returned')
                    """,
                    (claim["found_item_id"],),
                ).fetchone()
                if existing is not None:
                    raise ConflictError(
                        f"Duplicate approval blocked: claim #{existing['id']} is already active for this item."
                    )

                conn.execute(
                    """
                    UPDATE claims
                    SET status = 'approved',
                        decision_reason = ?,
                        pickup_instructions = ?,
                        decided_by_admin_id = ?,
                        decided_at = ?
                    WHERE id = ? AND status = 'pending'
                    """,
                    (clean_reason, clean_pickup, actor["id"], now, claim_id),
                )
                conn.execute(
                    "UPDATE found_items SET status = 'claim_approved' WHERE id = ?",
                    (claim["found_item_id"],),
                )
                _log_audit(
                    conn,
                    actor,
                    "approve_claim",
                    "claim",
                    claim_id,
                    reason=clean_reason,
                    details={"found_item_id": int(claim["found_item_id"]), "pickup_provided": True},
                )
            else:
                conn.execute(
                    """
                    UPDATE claims
                    SET status = 'rejected',
                        decision_reason = ?,
                        pickup_instructions = NULL,
                        decided_by_admin_id = ?,
                        decided_at = ?
                    WHERE id = ? AND status = 'pending'
                    """,
                    (clean_reason, actor["id"], now, claim_id),
                )
                if claim["lost_item_id"] is not None:
                    conn.execute(
                        """
                        UPDATE lost_items SET status = 'open'
                        WHERE id = ? AND status = 'claim_pending'
                        """,
                        (claim["lost_item_id"],),
                    )
                _log_audit(
                    conn,
                    actor,
                    "reject_claim",
                    "claim",
                    claim_id,
                    reason=clean_reason,
                    details={"found_item_id": int(claim["found_item_id"])},
                )

            updated = conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,)).fetchone()
            return dict(updated)
    except sqlite3.IntegrityError as exc:
        raise ConflictError("Duplicate approval blocked by database constraint.") from exc


def admin_update_pickup_instructions(
    actor_user_id: int,
    claim_id: int,
    pickup_instructions: str,
    reason: str = "Updated pickup instructions",
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Admin-only update to private pickup instructions on an approved claim."""
    clean_pickup = _validate_non_empty(pickup_instructions, "Pickup instructions", 1000)
    clean_reason = (reason or "").strip()[:500]
    with transaction(db_path, immediate=True) as conn:
        actor = _require_admin(conn, actor_user_id)
        claim = conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,)).fetchone()
        if claim is None:
            raise NotFoundError("Claim not found.")
        if claim["status"] != "approved":
            raise ConflictError("Pickup instructions can only be updated for an approved claim.")
        conn.execute(
            "UPDATE claims SET pickup_instructions = ? WHERE id = ?",
            (clean_pickup, claim_id),
        )
        _log_audit(
            conn,
            actor,
            "update_pickup_instructions",
            "claim",
            claim_id,
            reason=clean_reason,
        )
        row = conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,)).fetchone()
        return dict(row)


def admin_mark_item_returned(
    actor_user_id: int,
    claim_id: int,
    return_notes: str,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Admin-only return confirmation. Prevents duplicate returns atomically."""
    notes = _validate_non_empty(return_notes, "Return confirmation note", 800)
    now = _utc_now_iso()
    with transaction(db_path, immediate=True) as conn:
        actor = _require_admin(conn, actor_user_id)
        claim = conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,)).fetchone()
        if claim is None:
            raise NotFoundError("Claim not found.")
        if claim["status"] == "returned":
            raise ConflictError("Duplicate return blocked: this claim is already marked returned.")
        if claim["status"] != "approved":
            raise ConflictError("Only an approved claim can be marked as returned.")

        found = conn.execute(
            "SELECT * FROM found_items WHERE id = ?",
            (claim["found_item_id"],),
        ).fetchone()
        if found is None:
            raise NotFoundError("Associated found item not found.")
        if found["status"] == "returned":
            raise ConflictError("Duplicate return blocked: this found item is already marked returned.")

        conn.execute(
            """
            UPDATE claims
            SET status = 'returned',
                returned_by_admin_id = ?,
                returned_at = ?,
                return_notes = ?
            WHERE id = ? AND status = 'approved'
            """,
            (actor["id"], now, notes, claim_id),
        )
        conn.execute(
            """
            UPDATE found_items
            SET status = 'returned',
                returned_by_admin_id = ?,
                returned_at = ?,
                return_notes = ?
            WHERE id = ? AND status = 'claim_approved'
            """,
            (actor["id"], now, notes, claim["found_item_id"]),
        )
        if claim["lost_item_id"] is not None:
            conn.execute(
                "UPDATE lost_items SET status = 'returned' WHERE id = ?",
                (claim["lost_item_id"],),
            )
        _log_audit(
            conn,
            actor,
            "mark_returned",
            "found_item",
            int(claim["found_item_id"]),
            reason=notes,
            details={"claim_id": claim_id},
        )
        updated = conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,)).fetchone()
        return dict(updated)


# ---------------------------------------------------------------------------
# Private Messaging (strict participant + admin isolation)
# ---------------------------------------------------------------------------

def _can_access_thread(conn: sqlite3.Connection, actor: Dict[str, Any], thread: sqlite3.Row) -> bool:
    if actor["role"] == "admin":
        return True
    if int(thread["initiator_id"]) == actor["id"]:
        return True
    if thread["channel"] == "finder" and thread["found_item_id"] is not None:
        found = conn.execute(
            "SELECT finder_id FROM found_items WHERE id = ?",
            (thread["found_item_id"],),
        ).fetchone()
        if found is not None and int(found["finder_id"]) == actor["id"]:
            return True
    return False


def create_message_thread(
    actor_user_id: int,
    channel: str,
    subject: str,
    initial_body: str,
    found_item_id: Optional[int] = None,
    lost_item_id: Optional[int] = None,
    claim_id: Optional[int] = None,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Start a private message thread with either the item finder or admin."""
    if channel not in MESSAGE_CHANNELS:
        raise ServiceError("Channel must be 'finder' or 'admin'.")
    if found_item_id is None and lost_item_id is None:
        raise ServiceError("A message thread must reference a lost or found item.")
    if channel == "finder" and found_item_id is None:
        raise ServiceError("Messaging a finder requires selecting a found item.")
    clean_subject = _validate_non_empty(subject, "Subject", 160)
    clean_body = _validate_non_empty(initial_body, "Message", 2000)
    now = _utc_now_iso()

    with transaction(db_path) as conn:
        actor = _load_actor(conn, actor_user_id)
        if found_item_id is not None:
            found = conn.execute("SELECT id FROM found_items WHERE id = ?", (found_item_id,)).fetchone()
            if found is None:
                raise NotFoundError("Found item not found.")
        if lost_item_id is not None:
            lost = conn.execute("SELECT reporter_id FROM lost_items WHERE id = ?", (lost_item_id,)).fetchone()
            if lost is None:
                raise NotFoundError("Lost item not found.")
            if actor["role"] != "admin" and int(lost["reporter_id"]) != actor["id"]:
                raise AuthorizationError("Cannot reference another user's lost-item report.")
        if claim_id is not None:
            claim = conn.execute("SELECT claimant_id FROM claims WHERE id = ?", (claim_id,)).fetchone()
            if claim is None:
                raise NotFoundError("Claim not found.")
            if actor["role"] != "admin" and int(claim["claimant_id"]) != actor["id"]:
                raise AuthorizationError("Cannot link another user's claim.")

        cur = conn.execute(
            """
            INSERT INTO message_threads (
                found_item_id, lost_item_id, claim_id, channel, initiator_id, subject, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (found_item_id, lost_item_id, claim_id, channel, actor["id"], clean_subject, now),
        )
        thread_id = int(cur.lastrowid)
        conn.execute(
            "INSERT INTO messages (thread_id, sender_id, body, created_at) VALUES (?, ?, ?, ?)",
            (thread_id, actor["id"], clean_body, now),
        )
        _log_audit(
            conn,
            actor,
            "create_thread",
            "message_thread",
            thread_id,
            details={"channel": channel, "found_item_id": found_item_id, "lost_item_id": lost_item_id},
        )
        row = conn.execute("SELECT * FROM message_threads WHERE id = ?", (thread_id,)).fetchone()
        return dict(row)


def send_message(
    actor_user_id: int,
    thread_id: int,
    body: str,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    clean_body = _validate_non_empty(body, "Message", 2000)
    now = _utc_now_iso()
    with transaction(db_path) as conn:
        actor = _load_actor(conn, actor_user_id)
        thread = conn.execute("SELECT * FROM message_threads WHERE id = ?", (thread_id,)).fetchone()
        if thread is None:
            raise NotFoundError("Message thread not found.")
        if not _can_access_thread(conn, actor, thread):
            raise AuthorizationError("You do not have permission to post in this private thread.")
        cur = conn.execute(
            "INSERT INTO messages (thread_id, sender_id, body, created_at) VALUES (?, ?, ?, ?)",
            (thread_id, actor["id"], clean_body, now),
        )
        row = conn.execute("SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)).fetchone()
        return dict(row)


def list_accessible_threads(actor_user_id: int, db_path: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    """List only message threads the authenticated actor is authorized to view."""
    conn = connect(db_path)
    try:
        actor = _load_actor(conn, actor_user_id)
        if actor["role"] == "admin":
            rows = conn.execute(
                """
                SELECT t.*,
                       init_u.full_name AS initiator_name,
                       init_u.role AS initiator_role,
                       f.item_name AS found_item_name,
                       l.item_name AS lost_item_name,
                       (SELECT COUNT(*) FROM messages m WHERE m.thread_id = t.id) AS message_count,
                       (SELECT MAX(m.created_at) FROM messages m WHERE m.thread_id = t.id) AS last_message_at
                FROM message_threads t
                JOIN users init_u ON init_u.id = t.initiator_id
                LEFT JOIN found_items f ON f.id = t.found_item_id
                LEFT JOIN lost_items l ON l.id = t.lost_item_id
                ORDER BY COALESCE(last_message_at, t.created_at) DESC, t.id DESC
                """
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT t.*,
                       init_u.full_name AS initiator_name,
                       init_u.role AS initiator_role,
                       f.item_name AS found_item_name,
                       l.item_name AS lost_item_name,
                       (SELECT COUNT(*) FROM messages m WHERE m.thread_id = t.id) AS message_count,
                       (SELECT MAX(m.created_at) FROM messages m WHERE m.thread_id = t.id) AS last_message_at
                FROM message_threads t
                JOIN users init_u ON init_u.id = t.initiator_id
                LEFT JOIN found_items f ON f.id = t.found_item_id
                LEFT JOIN lost_items l ON l.id = t.lost_item_id
                WHERE t.initiator_id = ?
                   OR (t.channel = 'finder' AND f.finder_id = ?)
                ORDER BY COALESCE(last_message_at, t.created_at) DESC, t.id DESC
                """,
                (actor["id"], actor["id"]),
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_thread_messages(
    actor_user_id: int,
    thread_id: int,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Fetch a thread and its messages after verifying participant/admin access."""
    conn = connect(db_path)
    try:
        actor = _load_actor(conn, actor_user_id)
        thread = conn.execute(
            """
            SELECT t.*,
                   init_u.full_name AS initiator_name,
                   init_u.role AS initiator_role,
                   f.item_name AS found_item_name,
                   f.finder_id,
                   l.item_name AS lost_item_name
            FROM message_threads t
            JOIN users init_u ON init_u.id = t.initiator_id
            LEFT JOIN found_items f ON f.id = t.found_item_id
            LEFT JOIN lost_items l ON l.id = t.lost_item_id
            WHERE t.id = ?
            """,
            (thread_id,),
        ).fetchone()
        if thread is None:
            raise NotFoundError("Message thread not found.")
        if not _can_access_thread(conn, actor, thread):
            raise AuthorizationError("You do not have permission to view this private conversation.")
        msgs = conn.execute(
            """
            SELECT m.*, u.full_name AS sender_name, u.role AS sender_role
            FROM messages m
            JOIN users u ON u.id = m.sender_id
            WHERE m.thread_id = ?
            ORDER BY m.created_at ASC, m.id ASC
            """,
            (thread_id,),
        ).fetchall()
        return {"thread": dict(thread), "messages": [dict(r) for r in msgs]}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Admin Audit Log & Dashboard Metrics
# ---------------------------------------------------------------------------

def list_audit_logs_admin(
    actor_user_id: int,
    limit: int = 100,
    db_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    conn = connect(db_path)
    try:
        _require_admin(conn, actor_user_id)
        rows = conn.execute(
            """
            SELECT a.*, u.full_name AS actor_name, u.email AS actor_email
            FROM audit_logs a
            JOIN users u ON u.id = a.actor_user_id
            ORDER BY a.id DESC
            LIMIT ?
            """,
            (max(1, min(int(limit), 500)),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_admin_metrics(actor_user_id: int, db_path: Optional[Path | str] = None) -> Dict[str, int]:
    conn = connect(db_path)
    try:
        _require_admin(conn, actor_user_id)
        return {
            "lost_reports": int(conn.execute("SELECT COUNT(*) FROM lost_items").fetchone()[0]),
            "found_items": int(conn.execute("SELECT COUNT(*) FROM found_items").fetchone()[0]),
            "pending_claims": int(
                conn.execute("SELECT COUNT(*) FROM claims WHERE status = 'pending'").fetchone()[0]
            ),
            "approved_claims": int(
                conn.execute("SELECT COUNT(*) FROM claims WHERE status = 'approved'").fetchone()[0]
            ),
            "returned_items": int(
                conn.execute("SELECT COUNT(*) FROM found_items WHERE status = 'returned'").fetchone()[0]
            ),
            "message_threads": int(conn.execute("SELECT COUNT(*) FROM message_threads").fetchone()[0]),
        }
    finally:
        conn.close()
