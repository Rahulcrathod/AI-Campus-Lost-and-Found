"""Streamlit AppTest smoke tests verifying UI renders across all roles without exceptions."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_renders_login_screen_without_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAMPUS_LAF_DB_PATH", str(tmp_path / "smoke.db"))
    monkeypatch.setenv("CAMPUS_LAF_UPLOADS_DIR", str(tmp_path / "uploads"))
    at = AppTest.from_file(str(APP_PATH), default_timeout=25)
    at.run()
    assert len(at.exception) == 0
    assert any("Sign In" in t.label for t in at.tabs)


def test_app_renders_student_staff_and_admin_portals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAMPUS_LAF_DB_PATH", str(tmp_path / "smoke_roles.db"))
    monkeypatch.setenv("CAMPUS_LAF_UPLOADS_DIR", str(tmp_path / "uploads"))
    from src.db import init_db
    from src.seed import seed_database
    from src.services import authenticate_user

    init_db()
    seed_database()

    # Student portal
    student = authenticate_user("student@campus.edu", "StudentPass123!")
    at_stu = AppTest.from_file(str(APP_PATH), default_timeout=25)
    at_stu.session_state["user_id"] = student["id"]
    at_stu.run()
    assert len(at_stu.exception) == 0
    labels_stu = [t.label for t in at_stu.tabs]
    assert "I lost an item" in labels_stu
    assert "I found an item" in labels_stu

    # Staff portal (same two core options, no management dashboard)
    staff = authenticate_user("staff@campus.edu", "StaffPass123!")
    at_stf = AppTest.from_file(str(APP_PATH), default_timeout=25)
    at_stf.session_state["user_id"] = staff["id"]
    at_stf.run()
    assert len(at_stf.exception) == 0
    labels_stf = [t.label for t in at_stf.tabs]
    assert "I lost an item" in labels_stf
    assert "I found an item" in labels_stf
    assert "Audit Log" not in labels_stf

    # Admin dashboard
    admin = authenticate_user("admin@campus.edu", "AdminPass123!")
    at_adm = AppTest.from_file(str(APP_PATH), default_timeout=25)
    at_adm.session_state["user_id"] = admin["id"]
    at_adm.run()
    assert len(at_adm.exception) == 0
    labels_adm = [t.label for t in at_adm.tabs]
    assert any("Pending Claims" in l for l in labels_adm)
    assert "Audit Log" in labels_adm
