"""Idempotent demo database seeding with all 3 roles and 6 fictional found items."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from src.config import SAMPLE_PHOTOS_DIR, get_db_path, get_uploads_dir
from src.db import init_db, transaction
from src.security import hash_password, validate_and_save_photo

DEMO_ACCOUNTS = [
    {
        "full_name": "Alex Rivera",
        "email": "student@campus.edu",
        "role": "student",
        "password": "StudentPass123!",
    },
    {
        "full_name": "Maya Patel",
        "email": "maya@campus.edu",
        "role": "student",
        "password": "MayaPass123!",
    },
    {
        "full_name": "Prof. Jordan Lee",
        "email": "staff@campus.edu",
        "role": "staff",
        "password": "StaffPass123!",
    },
    {
        "full_name": "Casey Morgan (Admin)",
        "email": "admin@campus.edu",
        "role": "admin",
        "password": "AdminPass123!",
    },
]

DEMO_FOUND_ITEMS = [
    {
        "finder_email": "staff@campus.edu",
        "item_name": "Navy Blue Insulated Water Bottle",
        "description": "Matte navy blue stainless steel water bottle with a black loop cap and a tiny scuff near the bottom rim.",
        "general_location": "Main Library - 2nd Floor Study Table",
        "date_found": "2026-12-20",
        "optional_message": "Turned in to the Campus Safety Lost & Found desk inside the Student Union.",
        "sample_file": "water_bottle.png",
    },
    {
        "finder_email": "student@campus.edu",
        "item_name": "Silver Wire-Frame Glasses in Brown Case",
        "description": "Thin silver rectangular eyeglasses inside an open dark brown faux-leather hard case.",
        "general_location": "Science Building - Room 204",
        "date_found": "2026-12-21",
        "optional_message": "Left on the second row desk after the afternoon chemistry lab.",
        "sample_file": "glasses_case.png",
    },
    {
        "finder_email": "maya@campus.edu",
        "item_name": "Black Canvas Backpack with Red Tag",
        "description": "Matte black canvas student backpack with a front zippered pocket and a small woven red fabric tag on the zipper pull.",
        "general_location": "Student Union Cafeteria - Booth 7",
        "date_found": "2026-12-22",
        "optional_message": "Handed straight to the cafeteria supervisor; no contents inspected beyond ensuring safety.",
        "sample_file": "black_backpack.png",
    },
    {
        "finder_email": "staff@campus.edu",
        "item_name": "White Wireless Earbuds Charging Case",
        "description": "Closed glossy white rounded oval earbuds charging case with a small green indicator light on the front.",
        "general_location": "Gymnasium - East Bleachers",
        "date_found": "2026-12-23",
        "optional_message": "Found after intramural basketball practice.",
        "sample_file": "earbuds_case.png",
    },
    {
        "finder_email": "student@campus.edu",
        "item_name": "Teal Spiral Notebook & Blue Gel Pen",
        "description": "Teal hardcover spiral-bound notebook with a black elastic closure band and a blue gel pen clipped along the side.",
        "general_location": "Engineering Hall - Lecture Room 101",
        "date_found": "2026-12-24",
        "optional_message": "Found beneath seat C14.",
        "sample_file": "notebook_pen.png",
    },
    {
        "finder_email": "maya@campus.edu",
        "item_name": "Maroon Lanyard with Brass Keys",
        "description": "Maroon woven fabric lanyard holding two brass house-style keys and a plain blank white campus card on a silver keyring.",
        "general_location": "North Parking Lot - Walkway Bench",
        "date_found": "2026-12-25",
        "optional_message": "Kept sealed at the main admin desk; owner must describe the key tag/card detail to claim.",
        "sample_file": "keys_lanyard.png",
    },
]

DEMO_LOST_ITEMS = [
    {
        "reporter_email": "student@campus.edu",
        "item_name": "Navy Blue Water Bottle",
        "description": "Dark navy insulated stainless bottle with a black carry-loop cap.",
        "last_seen_location": "Main Library 2nd Floor",
        "date_lost": "2026-12-19",
        "private_identifying_detail": "Small engraved initial 'A.R.' underneath the bottom rubber base and a faint diagonal scratch near the rim.",
    },
    {
        "reporter_email": "staff@campus.edu",
        "item_name": "Purple Violin Case",
        "description": "Hard-shell glossy purple full-size violin case with silver latches and a shoulder strap.",
        "last_seen_location": "Music Conservatory - Practice Wing",
        "date_lost": "2026-12-24",
        "private_identifying_detail": "Plaid green sticker inside the bow compartment and a brass luggage tag hidden in the side pocket.",
    },
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def seed_database(
    db_path: Optional[Path | str] = None,
    uploads_dir: Optional[Path | str] = None,
    sample_photos_dir: Optional[Path | str] = None,
) -> Dict[str, int]:
    """Seed demo accounts, 6 found items with photos, and 2 sample lost items (idempotent)."""
    resolved_db = init_db(db_path)
    target_uploads = get_uploads_dir(uploads_dir)
    photos_root = Path(sample_photos_dir) if sample_photos_dir else SAMPLE_PHOTOS_DIR
    now = _utc_now_iso()

    counts = {"users_added": 0, "found_added": 0, "lost_added": 0}
    email_to_id: Dict[str, int] = {}

    with transaction(resolved_db) as conn:
        for acct in DEMO_ACCOUNTS:
            existing = conn.execute(
                "SELECT id FROM users WHERE email = ?",
                (acct["email"],),
            ).fetchone()
            if existing is None:
                cur = conn.execute(
                    """
                    INSERT INTO users (full_name, email, role, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        acct["full_name"],
                        acct["email"],
                        acct["role"],
                        hash_password(acct["password"]),
                        now,
                    ),
                )
                email_to_id[acct["email"]] = int(cur.lastrowid)
                counts["users_added"] += 1
            else:
                email_to_id[acct["email"]] = int(existing["id"])

        existing_found = int(conn.execute("SELECT COUNT(*) FROM found_items").fetchone()[0])
        if existing_found == 0:
            for item in DEMO_FOUND_ITEMS:
                photo_path = photos_root / item["sample_file"]
                if not photo_path.exists():
                    raise FileNotFoundError(
                        f"Sample photo missing: {photo_path}. Run scripts/generate_assets.py first."
                    )
                stored_name, mime = validate_and_save_photo(
                    photo_path.read_bytes(),
                    photo_path.name,
                    target_uploads,
                )
                conn.execute(
                    """
                    INSERT INTO found_items (
                        finder_id, item_name, description, general_location,
                        date_found, optional_message, photo_filename, photo_mime_type,
                        status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'available', ?)
                    """,
                    (
                        email_to_id[item["finder_email"]],
                        item["item_name"],
                        item["description"],
                        item["general_location"],
                        item["date_found"],
                        item["optional_message"],
                        stored_name,
                        mime,
                        now,
                    ),
                )
                counts["found_added"] += 1

        existing_lost = int(conn.execute("SELECT COUNT(*) FROM lost_items").fetchone()[0])
        if existing_lost == 0:
            for lost in DEMO_LOST_ITEMS:
                conn.execute(
                    """
                    INSERT INTO lost_items (
                        reporter_id, item_name, description, last_seen_location,
                        date_lost, private_identifying_detail, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'open', ?)
                    """,
                    (
                        email_to_id[lost["reporter_email"]],
                        lost["item_name"],
                        lost["description"],
                        lost["last_seen_location"],
                        lost["date_lost"],
                        lost["private_identifying_detail"],
                        now,
                    ),
                )
                counts["lost_added"] += 1

    return counts
