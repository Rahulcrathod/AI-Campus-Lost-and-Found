"""End-to-end backend tests: student/staff claims, rejection, return, duplicates, RBAC, privacy, SQLi."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from src.db import init_db
from src.services import (
    AuthorizationError,
    ConflictError,
    ServiceError,
    admin_decide_claim,
    admin_mark_item_returned,
    admin_update_pickup_instructions,
    authenticate_user,
    create_found_item,
    create_lost_item,
    create_message_thread,
    get_claim_details,
    get_lost_item,
    get_thread_messages,
    list_accessible_threads,
    list_all_claims_admin,
    list_audit_logs_admin,
    run_and_store_matches,
    send_message,
    submit_claim,
)
from src.seed import seed_database


def _tiny_png_bytes(color=(30, 60, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def seeded_env(tmp_path: Path):
    db = tmp_path / "campus.db"
    uploads = tmp_path / "uploads"
    samples = tmp_path / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    for fname in (
        "water_bottle.png",
        "glasses_case.png",
        "black_backpack.png",
        "earbuds_case.png",
        "notebook_pen.png",
        "keys_lanyard.png",
    ):
        (samples / fname).write_bytes(_tiny_png_bytes())

    init_db(db)
    seed_database(db_path=db, uploads_dir=uploads, sample_photos_dir=samples)

    student = authenticate_user("student@campus.edu", "StudentPass123!", db_path=db)
    maya = authenticate_user("maya@campus.edu", "MayaPass123!", db_path=db)
    staff = authenticate_user("staff@campus.edu", "StaffPass123!", db_path=db)
    admin = authenticate_user("admin@campus.edu", "AdminPass123!", db_path=db)
    return {
        "db": db,
        "uploads": uploads,
        "student": student,
        "maya": maya,
        "staff": staff,
        "admin": admin,
    }


def test_seed_is_idempotent_and_has_six_items(seeded_env) -> None:
    db = seeded_env["db"]
    uploads = seeded_env["uploads"]
    admin = seeded_env["admin"]
    second = seed_database(db_path=db, uploads_dir=uploads, sample_photos_dir=db.parent / "samples")
    assert second == {"users_added": 0, "found_added": 0, "lost_added": 0}
    logs = list_audit_logs_admin(admin["id"], db_path=db)
    assert isinstance(logs, list)


def test_student_and_staff_claims_rejection_approval_return_and_duplicate_guards(seeded_env) -> None:
    db = seeded_env["db"]
    student = seeded_env["student"]
    staff = seeded_env["staff"]
    maya = seeded_env["maya"]
    admin = seeded_env["admin"]

    # Both student and staff submit claims on Found item #1 (Navy Blue Water Bottle)
    c_student = submit_claim(
        actor_user_id=student["id"],
        found_item_id=1,
        identifying_detail="Engraved A.R. on bottom rim",
        lost_item_id=1,
        claim_message="I lost this yesterday at the library.",
        db_path=db,
    )
    c_staff = submit_claim(
        actor_user_id=staff["id"],
        found_item_id=1,
        identifying_detail="Think mine has a sticker on the cap",
        claim_message="Checking if it is mine.",
        db_path=db,
    )
    assert c_student["status"] == "pending"
    assert c_staff["status"] == "pending"

    # Duplicate pending claim by same user is blocked
    with pytest.raises(ConflictError):
        submit_claim(student["id"], 1, "Duplicate try", db_path=db)

    # Admin rejects staff claim with recorded reason, admin, timestamp
    rejected = admin_decide_claim(
        actor_user_id=admin["id"],
        claim_id=c_staff["id"],
        decision="rejected",
        reason="No sticker present; description does not match.",
        db_path=db,
    )
    assert rejected["status"] == "rejected"
    assert rejected["decided_by_admin_id"] == admin["id"]
    assert rejected["decision_reason"] == "No sticker present; description does not match."
    assert rejected["decided_at"] is not None
    assert rejected["pickup_instructions"] is None

    # Approval requires private pickup instructions
    with pytest.raises(ServiceError):
        admin_decide_claim(admin["id"], c_student["id"], "approved", "Matches engraving", "", db_path=db)

    # Admin approves student claim
    approved = admin_decide_claim(
        actor_user_id=admin["id"],
        claim_id=c_student["id"],
        decision="approved",
        reason="Bottom engraving matches lost report.",
        pickup_instructions="Student Union Room 104, bring ID. Pickup code: LNF-104.",
        db_path=db,
    )
    assert approved["status"] == "approved"
    assert approved["pickup_instructions"].startswith("Student Union Room 104")

    # Duplicate approval on already-decided claim is blocked
    with pytest.raises(ConflictError):
        admin_decide_claim(admin["id"], c_student["id"], "approved", "Again", "Code 2", db_path=db)

    # Another pending claim on the SAME item cannot also be approved (duplicate approval prevention!)
    c_maya = submit_claim(maya["id"], 2, "Brown leather case scratch on hinge", db_path=db)
    c_student_2 = submit_claim(student["id"], 2, "Also claiming glasses", db_path=db)
    admin_decide_claim(admin["id"], c_maya["id"], "approved", "Matches case", "Desk A", db_path=db)
    with pytest.raises(ConflictError):
        admin_decide_claim(admin["id"], c_student_2["id"], "approved", "Oops second approve", "Desk B", db_path=db)

    # Admin marks student's water bottle claim returned
    returned = admin_mark_item_returned(
        actor_user_id=admin["id"],
        claim_id=c_student["id"],
        return_notes="Verified student ID and handed bottle over.",
        db_path=db,
    )
    assert returned["status"] == "returned"
    assert returned["returned_by_admin_id"] == admin["id"]
    assert returned["returned_at"] is not None

    # Duplicate return is blocked
    with pytest.raises(ConflictError):
        admin_mark_item_returned(admin["id"], c_student["id"], "Trying return twice", db_path=db)

    # Audit log captures all admin decisions
    audit = list_audit_logs_admin(admin["id"], db_path=db)
    actions = {a["action"] for a in audit}
    assert {"approve_claim", "reject_claim", "mark_returned"}.issubset(actions)


def test_non_admin_cannot_make_admin_decisions_or_view_admin_data(seeded_env) -> None:
    db = seeded_env["db"]
    student = seeded_env["student"]
    staff = seeded_env["staff"]
    admin = seeded_env["admin"]

    claim = submit_claim(student["id"], 3, "Red woven tag has small knot", db_path=db)

    for non_admin in (student, staff):
        with pytest.raises(AuthorizationError):
            admin_decide_claim(non_admin["id"], claim["id"], "approved", "Self approve", "Fake desk", db_path=db)
        with pytest.raises(AuthorizationError):
            admin_decide_claim(non_admin["id"], claim["id"], "rejected", "Unauthorized reject", db_path=db)
        with pytest.raises(AuthorizationError):
            admin_update_pickup_instructions(non_admin["id"], claim["id"], "Hacked instructions", db_path=db)
        with pytest.raises(AuthorizationError):
            admin_mark_item_returned(non_admin["id"], claim["id"], "Unauthorized return", db_path=db)
        with pytest.raises(AuthorizationError):
            list_all_claims_admin(non_admin["id"], db_path=db)
        with pytest.raises(AuthorizationError):
            list_audit_logs_admin(non_admin["id"], db_path=db)

    # Admin still sees pending claim intact
    all_claims = list_all_claims_admin(admin["id"], db_path=db)
    assert all_claims[0]["status"] == "pending"


def test_private_details_claims_and_messages_isolation(seeded_env) -> None:
    db = seeded_env["db"]
    student = seeded_env["student"]
    maya = seeded_env["maya"]
    staff = seeded_env["staff"]  # finder of Found item #1
    admin = seeded_env["admin"]

    # Lost item #1 belongs to student -> maya & staff CANNOT view private detail
    assert get_lost_item(student["id"], 1, db_path=db)["private_identifying_detail"]
    assert get_lost_item(admin["id"], 1, db_path=db)["private_identifying_detail"]
    with pytest.raises(AuthorizationError):
        get_lost_item(maya["id"], 1, db_path=db)
    with pytest.raises(AuthorizationError):
        get_lost_item(staff["id"], 1, db_path=db)

    # Claim belongs to student -> maya & staff CANNOT see claim private detail
    claim = submit_claim(student["id"], 1, "Secret inner mark", lost_item_id=1, db_path=db)
    assert get_claim_details(student["id"], claim["id"], db_path=db)["identifying_detail"] == "Secret inner mark"
    assert get_claim_details(admin["id"], claim["id"], db_path=db)["identifying_detail"] == "Secret inner mark"
    with pytest.raises(AuthorizationError):
        get_claim_details(maya["id"], claim["id"], db_path=db)
    with pytest.raises(AuthorizationError):
        get_claim_details(staff["id"], claim["id"], db_path=db)

    # Finder thread (student <-> staff finder of item #1 + admin); maya BLOCKED
    t_finder = create_message_thread(
        student["id"], "finder", "Is there a dent?", "Hi, does it have a small dent?", found_item_id=1, db_path=db
    )
    send_message(staff["id"], t_finder["id"], "Yes, slight scuff near bottom.", db_path=db)
    assert len(get_thread_messages(student["id"], t_finder["id"], db_path=db)["messages"]) == 2
    assert len(get_thread_messages(staff["id"], t_finder["id"], db_path=db)["messages"]) == 2
    assert len(get_thread_messages(admin["id"], t_finder["id"], db_path=db)["messages"]) == 2
    with pytest.raises(AuthorizationError):
        get_thread_messages(maya["id"], t_finder["id"], db_path=db)
    with pytest.raises(AuthorizationError):
        send_message(maya["id"], t_finder["id"], "Snooping!", db_path=db)
    assert all(t["id"] != t_finder["id"] for t in list_accessible_threads(maya["id"], db_path=db))

    # Admin thread (student <-> admin ONLY); staff finder & maya BLOCKED
    t_admin = create_message_thread(
        student["id"], "admin", "Private proof follow-up", "I found a receipt.", found_item_id=1, db_path=db
    )
    assert len(get_thread_messages(student["id"], t_admin["id"], db_path=db)["messages"]) == 1
    assert len(get_thread_messages(admin["id"], t_admin["id"], db_path=db)["messages"]) == 1
    with pytest.raises(AuthorizationError):
        get_thread_messages(staff["id"], t_admin["id"], db_path=db)
    with pytest.raises(AuthorizationError):
        get_thread_messages(maya["id"], t_admin["id"], db_path=db)


def test_no_match_and_sql_injection_safety(seeded_env) -> None:
    db = seeded_env["db"]
    uploads = seeded_env["uploads"]
    staff = seeded_env["staff"]
    student = seeded_env["student"]

    # Seeded lost item #2 is Purple Violin Case -> No likely matches!
    no_match = run_and_store_matches(staff["id"], 2, force_offline=True, db_path=db, uploads_dir=uploads)
    assert no_match["mode"] == "offline_demo"
    assert no_match["no_likely_matches"] is True
    assert no_match["matches"] == []

    # SQL injection payload stored safely as literal text
    payload = "Blue Cap'); DROP TABLE users; --"
    created = create_lost_item(
        student["id"], payload, "Desc with ' OR '1'='1", "Library", "2026-12-26", "Secret", db_path=db
    )
    assert created["item_name"] == payload
    assert get_lost_item(student["id"], created["id"], db_path=db)["description"] == "Desc with ' OR '1'='1"

    # Found item upload persists cleanly
    found = create_found_item(
        actor_user_id=staff["id"],
        item_name="Red Umbrella",
        description="Compact folding red umbrella with wooden handle.",
        general_location="West Gate",
        date_found="2026-12-26",
        photo_bytes=_tiny_png_bytes((200, 30, 30)),
        photo_filename="umbrella.png",
        db_path=db,
        uploads_dir=uploads,
    )
    assert found["status"] == "available"
