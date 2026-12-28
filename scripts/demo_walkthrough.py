"""Repeatable end-to-end demo flow script (safe, isolated temporary DB by default).

Demonstrates:
  1. Seeded campus accounts & safe synthetic sample items
  2. Student submits a lost-item report (with private proof detail)
  3. Staff submits a found-item report with a validated photo
  4. Student runs text/photo search and lost-item AI matching (or explicit offline fallback)
  5. Student submits a pending claim; Admin approves (with private pickup instructions)
     or rejects (with mandatory reason) — non-admins are blocked
  6. Prints audit trail confirming full accountability

Usage:
  .venv\\Scripts\\python.exe scripts\\demo_walkthrough.py
"""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import init_db
from src.local_ai import get_local_ai_status
from src.seed import seed_database
from src.services import (
    AuthorizationError,
    admin_decide_claim,
    authenticate_user,
    create_found_item,
    create_lost_item,
    list_audit_logs_admin,
    run_and_store_matches,
    search_found_items,
    submit_claim,
)


def _make_sample_umbrella_png() -> bytes:
    """Create a simple synthetic red folding umbrella photo for the demo."""
    img = Image.new("RGB", (240, 240), (242, 245, 250))
    draw = ImageDraw.Draw(img)
    draw.pieslice([40, 40, 200, 175], start=180, end=360, fill=(190, 38, 48), outline=(120, 20, 28), width=3)
    draw.line([(120, 108), (120, 195)], fill=(90, 60, 40), width=6)
    draw.arc([120, 178, 152, 210], start=0, end=180, fill=(90, 60, 40), width=6)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_demo() -> None:
    status = get_local_ai_status()
    print("=== AI Campus Lost-and-Found: Repeatable Demo Flow ===")
    print(f"Local SigLIP 2 AI available: {status.available}")
    print(f"Engine status: {status.reason}")
    print()

    with tempfile.TemporaryDirectory(prefix="campus_laf_demo_") as tmp:
        db_path = Path(tmp) / "demo.db"
        uploads_dir = Path(tmp) / "uploads"
        init_db(db_path)
        seed_database(db_path=db_path, uploads_dir=uploads_dir)

        student = authenticate_user("student@campus.edu", "StudentPass123!", db_path=db_path)
        staff = authenticate_user("staff@campus.edu", "StaffPass123!", db_path=db_path)
        admin = authenticate_user("admin@campus.edu", "AdminPass123!", db_path=db_path)

        # 1. Student submits a lost-item report
        lost = create_lost_item(
            actor_user_id=student["id"],
            item_name="Red Folding Umbrella",
            description="Compact red umbrella with curved dark wooden handle.",
            last_seen_location="West Gate Bus Stop",
            date_lost="2026-12-26",
            private_identifying_detail="Tiny white tape strip wrapped inside handle ferrule.",
            db_path=db_path,
        )
        print(f"[1] Lost report created: #{lost['id']} — {lost['item_name']}")

        # 2. Staff submits a matching found-item report with synthetic photo
        umbrella_bytes = _make_sample_umbrella_png()
        found = create_found_item(
            actor_user_id=staff["id"],
            item_name="Red Compact Umbrella",
            description="Bright red folding umbrella with curved brown wooden handle.",
            general_location="West Gate Walkway",
            date_found="2026-12-26",
            photo_bytes=umbrella_bytes,
            photo_filename="red_umbrella.png",
            optional_message="Turned in at Student Union desk.",
            db_path=db_path,
            uploads_dir=uploads_dir,
        )
        print(f"[2] Found report created: #{found['id']} — {found['item_name']}")

        # 3. Run multimodal search (text query) — verify privacy & disclaimer
        search = search_found_items(
            actor_user_id=student["id"],
            query_text="red umbrella wooden handle west gate",
            preferred_mode="auto",
            db_path=db_path,
            uploads_dir=uploads_dir,
        )
        print(
            f"[3] Search mode={search['mode']} | model={search['model_name']} | "
            f"is_fallback={search['is_fallback']}"
        )
        if search["is_fallback"]:
            print(f"    Fallback reason: {search['fallback_reason']}")
        top_search = search["results"][0] if search["results"] else None
        if top_search:
            print(
                f"    Top search hit: Found #{top_search['found_item_id']} "
                f"{top_search['item_name']} ({top_search['score']}/100, {top_search['confidence']})"
            )
            assert "finder_email" not in top_search and "optional_message" not in top_search

        # 4. Run lost-item matching
        match_run = run_and_store_matches(
            actor_user_id=student["id"],
            lost_item_id=lost["id"],
            preferred_mode="auto",
            db_path=db_path,
            uploads_dir=uploads_dir,
        )
        top_match = match_run["matches"][0] if match_run["matches"] else None
        print(
            f"[4] Match run mode={match_run['mode']} | is_fallback={match_run['is_fallback']} | "
            f"top={top_match['found_item_id'] if top_match else 'none'} "
            f"score={top_match['score'] if top_match else 0}/100"
        )
        print(f"    Disclaimer: {match_run['disclaimer']}")

        # 5. Student submits pending claim; verify student cannot self-approve
        claim = submit_claim(
            actor_user_id=student["id"],
            found_item_id=found["id"],
            identifying_detail="White tape strip inside handle ferrule.",
            lost_item_id=lost["id"],
            claim_message="This looks like my umbrella from West Gate.",
            db_path=db_path,
        )
        print(f"[5] Pending claim submitted: #{claim['id']} (status={claim['status']})")
        try:
            admin_decide_claim(
                student["id"], claim["id"], "approved", "Self approve attempt", "Desk", db_path=db_path
            )
            raise AssertionError("Student should not be able to approve a claim!")
        except AuthorizationError:
            print("    RBAC check OK: student blocked from approving claim.")

        # 6. Admin approves claim with mandatory reason + private pickup instructions
        approved = admin_decide_claim(
            actor_user_id=admin["id"],
            claim_id=claim["id"],
            decision="approved",
            reason="Verified white tape detail inside ferrule matches item.",
            pickup_instructions="Visit Campus Safety Desk, Student Union Room 104 with photo ID. Code: DEMO-204.",
            db_path=db_path,
        )
        print(f"[6] Admin approved Claim #{approved['id']} (status={approved['status']})")

        # 7. Audit trail check
        logs = list_audit_logs_admin(admin["id"], limit=10, db_path=db_path)
        print(f"[7] Audit log recorded {len(logs)} recent events; latest={logs[0]['action']}")
        print("=== Demo completed cleanly (isolated temp DB removed). ===")


if __name__ == "__main__":
    run_demo()
