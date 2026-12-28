"""SQLite database initialization and connection management."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from src.config import get_db_path

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    role TEXT NOT NULL CHECK (role IN ('student', 'staff', 'admin')),
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lost_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reporter_id INTEGER NOT NULL,
    item_name TEXT NOT NULL,
    description TEXT NOT NULL,
    last_seen_location TEXT NOT NULL,
    date_lost TEXT NOT NULL,
    private_identifying_detail TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'claim_pending', 'returned', 'closed')),
    created_at TEXT NOT NULL,
    FOREIGN KEY (reporter_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS found_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    finder_id INTEGER NOT NULL,
    item_name TEXT NOT NULL,
    description TEXT NOT NULL,
    general_location TEXT NOT NULL,
    date_found TEXT NOT NULL,
    optional_message TEXT NOT NULL DEFAULT '',
    photo_filename TEXT NOT NULL,
    photo_mime_type TEXT NOT NULL DEFAULT 'image/jpeg',
    status TEXT NOT NULL DEFAULT 'available'
        CHECK (status IN ('available', 'claim_approved', 'returned', 'archived')),
    returned_at TEXT,
    returned_by_admin_id INTEGER,
    return_notes TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (finder_id) REFERENCES users (id) ON DELETE CASCADE,
    FOREIGN KEY (returned_by_admin_id) REFERENCES users (id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    found_item_id INTEGER NOT NULL,
    lost_item_id INTEGER,
    claimant_id INTEGER NOT NULL,
    identifying_detail TEXT NOT NULL,
    claim_message TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'rejected', 'returned')),
    decision_reason TEXT,
    pickup_instructions TEXT,
    decided_by_admin_id INTEGER,
    decided_at TEXT,
    returned_by_admin_id INTEGER,
    returned_at TEXT,
    return_notes TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (found_item_id) REFERENCES found_items (id) ON DELETE CASCADE,
    FOREIGN KEY (lost_item_id) REFERENCES lost_items (id) ON DELETE SET NULL,
    FOREIGN KEY (claimant_id) REFERENCES users (id) ON DELETE CASCADE,
    FOREIGN KEY (decided_by_admin_id) REFERENCES users (id) ON DELETE SET NULL,
    FOREIGN KEY (returned_by_admin_id) REFERENCES users (id) ON DELETE SET NULL
);

-- Enforce at the DATABASE layer that a found item can have AT MOST ONE
-- approved or returned claim (prevents duplicate approvals even under races).
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_active_claim_per_found_item
ON claims (found_item_id)
WHERE status IN ('approved', 'returned');

-- Prevent duplicate pending claims by the same user for the same found item.
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_pending_claim_per_user_item
ON claims (found_item_id, claimant_id)
WHERE status = 'pending';

CREATE TABLE IF NOT EXISTS message_threads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    found_item_id INTEGER,
    lost_item_id INTEGER,
    claim_id INTEGER,
    channel TEXT NOT NULL CHECK (channel IN ('finder', 'admin')),
    initiator_id INTEGER NOT NULL,
    subject TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CHECK (found_item_id IS NOT NULL OR lost_item_id IS NOT NULL),
    FOREIGN KEY (found_item_id) REFERENCES found_items (id) ON DELETE CASCADE,
    FOREIGN KEY (lost_item_id) REFERENCES lost_items (id) ON DELETE CASCADE,
    FOREIGN KEY (claim_id) REFERENCES claims (id) ON DELETE SET NULL,
    FOREIGN KEY (initiator_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id INTEGER NOT NULL,
    sender_id INTEGER NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (thread_id) REFERENCES message_threads (id) ON DELETE CASCADE,
    FOREIGN KEY (sender_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS match_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lost_item_id INTEGER NOT NULL,
    requested_by_user_id INTEGER NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('local_siglip2', 'openai_live', 'offline_demo')),
    model_name TEXT NOT NULL,
    is_fallback INTEGER NOT NULL DEFAULT 0,
    fallback_reason TEXT NOT NULL DEFAULT '',
    no_likely_matches INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (lost_item_id) REFERENCES lost_items (id) ON DELETE CASCADE,
    FOREIGN KEY (requested_by_user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS item_embeddings (
    found_item_id INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    image_embedding BLOB,
    text_embedding BLOB,
    content_hash TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (found_item_id, model_name),
    FOREIGN KEY (found_item_id) REFERENCES found_items (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS match_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_run_id INTEGER NOT NULL,
    found_item_id INTEGER NOT NULL,
    rank INTEGER NOT NULL,
    score INTEGER NOT NULL CHECK (score >= 0 AND score <= 100),
    confidence TEXT NOT NULL CHECK (confidence IN ('high', 'medium', 'low')),
    reason TEXT NOT NULL,
    FOREIGN KEY (match_run_id) REFERENCES match_runs (id) ON DELETE CASCADE,
    FOREIGN KEY (found_item_id) REFERENCES found_items (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_user_id INTEGER NOT NULL,
    actor_role TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id INTEGER NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (actor_user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_lost_items_reporter ON lost_items (reporter_id);
CREATE INDEX IF NOT EXISTS idx_found_items_finder ON found_items (finder_id);
CREATE INDEX IF NOT EXISTS idx_claims_found_item ON claims (found_item_id);
CREATE INDEX IF NOT EXISTS idx_claims_claimant ON claims (claimant_id);
CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages (thread_id);
CREATE INDEX IF NOT EXISTS idx_audit_target ON audit_logs (target_type, target_id);
"""


def connect(db_path: Optional[Path | str] = None) -> sqlite3.Connection:
    """Open a configured SQLite connection with foreign keys and Row factory."""
    resolved = get_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


@contextmanager
def transaction(db_path: Optional[Path | str] = None, immediate: bool = False) -> Iterator[sqlite3.Connection]:
    """Context manager providing an atomic SQLite transaction."""
    conn = connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;" if immediate else "BEGIN;")
        yield conn
        conn.execute("COMMIT;")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()


def _migrate_match_runs_schema(conn: sqlite3.Connection) -> None:
    """Safely upgrade older match_runs tables to support local_siglip2 and fallback metadata."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'match_runs'"
    ).fetchone()
    if row is None or not row["sql"]:
        return

    table_sql = str(row["sql"])
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(match_runs)").fetchall()}
    needs_rebuild = "local_siglip2" not in table_sql
    needs_fallback_cols = "is_fallback" not in cols or "fallback_reason" not in cols

    if not needs_rebuild and not needs_fallback_cols:
        return

    if needs_rebuild:
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                CREATE TABLE match_runs_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lost_item_id INTEGER NOT NULL,
                    requested_by_user_id INTEGER NOT NULL,
                    mode TEXT NOT NULL CHECK (mode IN ('local_siglip2', 'openai_live', 'offline_demo')),
                    model_name TEXT NOT NULL,
                    is_fallback INTEGER NOT NULL DEFAULT 0,
                    fallback_reason TEXT NOT NULL DEFAULT '',
                    no_likely_matches INTEGER NOT NULL DEFAULT 0,
                    summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (lost_item_id) REFERENCES lost_items (id) ON DELETE CASCADE,
                    FOREIGN KEY (requested_by_user_id) REFERENCES users (id) ON DELETE CASCADE
                );
                """
            )
            has_fb = "is_fallback" in cols
            has_fbr = "fallback_reason" in cols
            fb_expr = "is_fallback" if has_fb else "CASE WHEN mode = 'offline_demo' THEN 1 ELSE 0 END"
            fbr_expr = "fallback_reason" if has_fbr else "''"
            conn.execute(
                f"""
                INSERT INTO match_runs_new (
                    id, lost_item_id, requested_by_user_id, mode, model_name,
                    is_fallback, fallback_reason, no_likely_matches, summary, created_at
                )
                SELECT id, lost_item_id, requested_by_user_id, mode, model_name,
                       {fb_expr}, {fbr_expr}, no_likely_matches, summary, created_at
                FROM match_runs;
                """
            )
            conn.execute("DROP TABLE match_runs;")
            conn.execute("ALTER TABLE match_runs_new RENAME TO match_runs;")
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.execute("PRAGMA foreign_keys = ON;")
    else:
        if "is_fallback" not in cols:
            conn.execute("ALTER TABLE match_runs ADD COLUMN is_fallback INTEGER NOT NULL DEFAULT 0;")
        if "fallback_reason" not in cols:
            conn.execute("ALTER TABLE match_runs ADD COLUMN fallback_reason TEXT NOT NULL DEFAULT '';")


def init_db(db_path: Optional[Path | str] = None) -> Path:
    """Create database tables and indexes if they do not exist, and run safe migrations."""
    resolved = get_db_path(db_path)
    conn = connect(resolved)
    try:
        conn.executescript(SCHEMA_SQL)
        _migrate_match_runs_schema(conn)
    finally:
        conn.close()
    return resolved
