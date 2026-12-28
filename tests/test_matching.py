"""Tests for OpenAI Responses API structured outputs, privacy boundary, and offline demo matching."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from src.matching import (
    MatchOutput,
    build_public_matching_payload,
    run_offline_demo_match,
    run_openai_responses_match,
)


def _save_png(path: Path, color=(25, 55, 110)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 60), color).save(path, format="PNG")


def test_privacy_filter_excludes_all_private_and_contact_data(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    _save_png(uploads / "item1.png")

    lost = {
        "item_name": "Navy Blue Water Bottle",
        "description": "Insulated bottle left at Main Library. Contact me at secret@campus.edu or 555-123-4567.",
        "last_seen_location": "Main Library 2nd Floor",
        "date_lost": "2026-12-19",
        "private_identifying_detail": "TOP_SECRET_ENGRAVING_XYZ999",
        "reporter_email": "alice.private@campus.edu",
        "reporter_name": "Alice Private",
    }
    found = [
        {
            "id": 1,
            "item_name": "Navy Blue Insulated Water Bottle",
            "description": "Matte navy steel bottle with loop lid. Call 555-987-6543.",
            "general_location": "Main Library",
            "date_found": "2026-12-20",
            "optional_message": "FINDER_PRIVATE_NOTE_DO_NOT_SEND",
            "finder_email": "finder.private@campus.edu",
            "photo_filename": "item1.png",
            "photo_mime_type": "image/png",
        }
    ]

    payload = build_public_matching_payload(lost, found, uploads, include_images=True)
    serialized = json.dumps(payload)

    assert "TOP_SECRET_ENGRAVING_XYZ999" not in serialized
    assert "alice.private@campus.edu" not in serialized
    assert "Alice Private" not in serialized
    assert "FINDER_PRIVATE_NOTE_DO_NOT_SEND" not in serialized
    assert "finder.private@campus.edu" not in serialized
    assert "secret@campus.edu" not in serialized
    assert "555-123-4567" not in serialized
    assert "555-987-6543" not in serialized
    assert "[redacted-email]" in serialized
    assert "[redacted-phone]" in serialized
    assert payload["found_candidates"][0]["image_data_url"].startswith("data:image/png;base64,")


def test_openai_responses_api_contract_and_strict_schema(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    _save_png(uploads / "bottle.png")

    captured = {}

    class FakeResponses:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                output_text=json.dumps(
                    {
                        "matches": [
                            {
                                "found_item_id": 10,
                                "score": 88,
                                "confidence": "high",
                                "reason": "Photo shows a matte navy blue bottle matching the description.",
                            },
                            {
                                "found_item_id": 999,  # hallucinated ID must be filtered out
                                "score": 95,
                                "confidence": "high",
                                "reason": "Should be discarded.",
                            },
                        ],
                        "no_likely_matches": False,
                        "summary": "Found 1 strong visual match for admin review.",
                    }
                )
            )

    fake_client = SimpleNamespace(responses=FakeResponses())

    lost = {
        "item_name": "Navy Blue Water Bottle",
        "description": "Matte navy insulated bottle.",
        "last_seen_location": "Main Library",
        "date_lost": "2026-12-19",
        "private_identifying_detail": "MUST_NOT_APPEAR_IN_REQUEST",
    }
    found = [
        {
            "id": 10,
            "item_name": "Navy Blue Insulated Water Bottle",
            "description": "Dark blue stainless steel bottle.",
            "general_location": "Main Library 2nd Floor",
            "date_found": "2026-12-20",
            "optional_message": "SECRET_FINDER_NOTE",
            "photo_filename": "bottle.png",
            "photo_mime_type": "image/png",
        }
    ]

    result = run_openai_responses_match(
        lost_item=lost,
        found_items=found,
        uploads_dir=uploads,
        api_key="sk-test-fake",
        model="gpt-4o-mini",
        client=fake_client,
    )

    assert result.mode == "openai_live"
    assert result.model_name == "gpt-4o-mini"
    assert len(result.output.matches) == 1
    assert result.output.matches[0].found_item_id == 10
    assert result.output.no_likely_matches is False

    # Verify strict Structured Output schema & multimodal input_image block
    fmt = captured["text"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["strict"] is True
    assert fmt["schema"]["additionalProperties"] is False
    content_blocks = captured["input"][0]["content"]
    assert any(block["type"] == "input_image" for block in content_blocks)
    req_dump = json.dumps(captured)
    assert "MUST_NOT_APPEAR_IN_REQUEST" not in req_dump
    assert "SECRET_FINDER_NOTE" not in req_dump


def test_offline_demo_match_and_no_match() -> None:
    found = [
        {
            "id": 1,
            "item_name": "Navy Blue Insulated Water Bottle",
            "description": "Matte navy blue stainless steel bottle with black loop cap.",
            "general_location": "Main Library 2nd Floor",
            "date_found": "2026-12-20",
        },
        {
            "id": 2,
            "item_name": "Silver Wire-Frame Glasses",
            "description": "Thin silver eyeglasses in dark brown leather case.",
            "general_location": "Science Building Room 204",
            "date_found": "2026-12-21",
        },
    ]

    matching_lost = {
        "item_name": "Navy Blue Water Bottle",
        "description": "Dark navy insulated flask with black loop lid.",
        "last_seen_location": "Main Library",
        "date_lost": "2026-12-19",
    }
    res_match = run_offline_demo_match(matching_lost, found)
    assert res_match.mode == "offline_demo"
    assert res_match.output.no_likely_matches is False
    assert res_match.output.matches[0].found_item_id == 1
    assert res_match.output.matches[0].score >= 60

    unrelated_lost = {
        "item_name": "Purple Violin Case",
        "description": "Hard-shell glossy purple full-size violin case with latches.",
        "last_seen_location": "Music Conservatory",
        "date_lost": "2026-12-24",
    }
    res_none = run_offline_demo_match(unrelated_lost, found)
    assert res_none.mode == "offline_demo"
    assert res_none.output.no_likely_matches is True
    assert res_none.output.matches == []
    assert res_none.output.summary == "No likely matches."


def test_schema_forbids_extra_fields() -> None:
    schema = MatchOutput.model_json_schema()
    assert schema["additionalProperties"] is False
    cand_schema = schema["$defs"]["CandidateMatch"]
    assert cand_schema["additionalProperties"] is False
