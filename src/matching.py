"""AI item matching via local SigLIP 2 (default free), optional OpenAI Responses API, and offline fallback."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from src.config import (
    MATCH_CONFIDENCE_THRESHOLD,
    MAX_MATCH_RESULTS,
    SCORE_DISCLAIMER,
    get_local_ai_model,
    get_openai_api_key,
    get_openai_model,
)
from src.local_ai import (
    EmbeddingEncoder,
    LocalAIUnavailableError,
    cosine_similarity,
    get_cached_encoder,
    get_local_ai_status,
    get_or_compute_found_embeddings,
    similarity_to_score,
)
from src.security import resolve_safe_photo_path

# Regex patterns to scrub accidental contact details before anything leaves the app
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\w)")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
        "from", "has", "have", "had", "in", "inside", "into", "is", "it", "its",
        "left", "lost", "found", "my", "near", "of", "on", "or", "small", "large",
        "that", "the", "this", "to", "very", "with", "without", "item", "campus",
        "building", "room", "floor", "hall", "area", "around", "about", "some",
    }
)

_CATEGORY_GROUPS: Dict[str, Tuple[str, ...]] = {
    "water bottle": ("bottle", "flask", "tumbler", "hydro", "hydroflask", "canteen", "thermos", "mug"),
    "glasses": ("glasses", "eyeglasses", "spectacles", "frames", "sunglasses", "specs", "optics"),
    "backpack": ("backpack", "bag", "rucksack", "knapsack", "pack", "daypack", "satchel", "tote"),
    "earbuds": ("earbuds", "earphones", "headphones", "airpods", "buds", "wireless", "charging case"),
    "notebook": ("notebook", "journal", "binder", "spiral", "notepad", "planner", "diary", "sketchbook"),
    "keys": ("key", "keys", "lanyard", "keychain", "keyring", "fob", "id card", "access card", "badge"),
    "wallet": ("wallet", "purse", "cardholder", "billfold", "pouch"),
    "phone": ("phone", "iphone", "android", "smartphone", "mobile", "pixel", "galaxy"),
    "laptop": ("laptop", "macbook", "notebook computer", "chromebook", "thinkpad", "charger"),
    "umbrella": ("umbrella", "parasol"),
    "jacket": ("jacket", "hoodie", "coat", "sweater", "sweatshirt", "cardigan", "fleece"),
    "watch": ("watch", "smartwatch", "apple watch", "fitbit", "garmin"),
    "instrument": ("violin", "guitar", "flute", "ukulele", "trumpet", "instrument"),
}

_COLORS = frozenset(
    {
        "black", "white", "blue", "navy", "red", "maroon", "green", "teal", "mint",
        "brown", "tan", "grey", "gray", "silver", "gold", "brass", "yellow",
        "purple", "violet", "pink", "orange", "beige", "cream", "clear",
    }
)


class CandidateMatch(BaseModel):
    """Single ranked match returned by the AI or offline demo engine."""

    model_config = ConfigDict(extra="forbid")

    found_item_id: int = Field(..., description="ID of the matching found item from the provided candidates.")
    score: int = Field(..., ge=0, le=100, description="Similarity score from 0 to 100.")
    confidence: Literal["high", "medium", "low"] = Field(
        ..., description="Confidence tier: high (75+), medium (55-74), low (45-54)."
    )
    reason: str = Field(..., description="Brief public explanation comparing description, photo, location, and date.")


class MatchOutput(BaseModel):
    """Structured Output schema enforced for OpenAI Responses API."""

    model_config = ConfigDict(extra="forbid")

    matches: List[CandidateMatch] = Field(
        ...,
        description="Ranked list of likely candidate matches (score >= 45). Empty if no likely matches.",
    )
    no_likely_matches: bool = Field(
        ...,
        description="True when no candidate found item is a likely match for the lost item.",
    )
    summary: str = Field(
        ...,
        description="Short summary for the user. Use 'No likely matches.' when matches is empty.",
    )


MatchMode = Literal["local_siglip2", "openai_live", "offline_demo"]


@dataclass
class MatchExecutionResult:
    """Wrapper combining structured matches with runtime mode and fallback metadata."""

    output: MatchOutput
    mode: MatchMode
    model_name: str
    is_fallback: bool = False
    fallback_reason: str = ""


@dataclass
class SearchMatchItem:
    """Privacy-safe ranked search result item (no finder email/name/notes)."""

    found_item_id: int
    item_name: str
    description: str
    general_location: str
    date_found: str
    photo_filename: str
    status: str
    score: int
    confidence: Literal["high", "medium", "low"]
    reason: str
    raw_similarity: Optional[float] = None


@dataclass
class SearchExecutionResult:
    """Multimodal search response with explicit engine provenance and ownership disclaimer."""

    results: List[SearchMatchItem]
    mode: MatchMode
    model_name: str
    is_fallback: bool
    fallback_reason: str
    query_modality: str
    disclaimer: str = SCORE_DISCLAIMER


class MatchingServiceError(RuntimeError):
    """Raised when live OpenAI matching fails to complete."""


def redact_contact_info(text: str) -> str:
    """Strip accidental emails, phone numbers, or URLs from public text before AI requests."""
    if not text:
        return ""
    cleaned = _EMAIL_RE.sub("[redacted-email]", text)
    cleaned = _PHONE_RE.sub("[redacted-phone]", cleaned)
    cleaned = _URL_RE.sub("[redacted-link]", cleaned)
    return cleaned.strip()


def encode_image_data_url(photo_path: Path, mime_type: str = "image/jpeg") -> str:
    """Encode a validated local image file as a base64 data URL for Responses API input_image."""
    raw = photo_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def build_public_matching_payload(
    lost_item: Dict[str, Any],
    found_items: Sequence[Dict[str, Any]],
    uploads_dir: Path,
    include_images: bool = True,
) -> Dict[str, Any]:
    """Build the STRICT privacy-filtered payload sent to the OpenAI Responses API.

    ONLY public descriptive fields and candidate photos are included.
    Explicitly EXCLUDES:
      - private_identifying_detail
      - finder optional_message
      - user emails, full names, IDs, roles, password hashes
      - claims, pickup instructions, and private messages
    """
    public_lost = {
        "item_name": redact_contact_info(str(lost_item.get("item_name", ""))),
        "description": redact_contact_info(str(lost_item.get("description", ""))),
        "last_seen_location": redact_contact_info(str(lost_item.get("last_seen_location", ""))),
        "date_lost": str(lost_item.get("date_lost", "")),
    }

    public_candidates: List[Dict[str, Any]] = []
    for item in found_items:
        entry: Dict[str, Any] = {
            "found_item_id": int(item["id"]),
            "item_name": redact_contact_info(str(item.get("item_name", ""))),
            "description": redact_contact_info(str(item.get("description", ""))),
            "general_location": redact_contact_info(str(item.get("general_location", ""))),
            "date_found": str(item.get("date_found", "")),
        }
        if include_images and item.get("photo_filename"):
            photo_path = resolve_safe_photo_path(str(item["photo_filename"]), uploads_dir)
            if photo_path.exists():
                mime = str(item.get("photo_mime_type") or "image/jpeg")
                entry["image_data_url"] = encode_image_data_url(photo_path, mime)
        public_candidates.append(entry)

    return {
        "lost_item": public_lost,
        "found_candidates": public_candidates,
    }


def _build_responses_input(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert the privacy-filtered payload into Responses API multimodal content blocks."""
    lost = payload["lost_item"]
    content: List[Dict[str, Any]] = [
        {
            "type": "input_text",
            "text": (
                "Compare this LOST campus item against the candidate FOUND items (text + photos).\n"
                f"LOST ITEM:\n"
                f"- Name: {lost['item_name']}\n"
                f"- Description: {lost['description']}\n"
                f"- Last-seen location: {lost['last_seen_location']}\n"
                f"- Date lost: {lost['date_lost']}\n\n"
                "CANDIDATE FOUND ITEMS:"
            ),
        }
    ]

    for cand in payload["found_candidates"]:
        content.append(
            {
                "type": "input_text",
                "text": (
                    f"\nCandidate found_item_id={cand['found_item_id']}\n"
                    f"- Name: {cand['item_name']}\n"
                    f"- Description: {cand['description']}\n"
                    f"- General location: {cand['general_location']}\n"
                    f"- Date found: {cand['date_found']}"
                ),
            }
        )
        if cand.get("image_data_url"):
            content.append(
                {
                    "type": "input_image",
                    "image_url": cand["image_data_url"],
                    "detail": "low",
                }
            )

    return [{"role": "user", "content": content}]


def _normalize_output(raw: MatchOutput, valid_ids: set[int]) -> MatchOutput:
    """Filter hallucinated IDs, enforce score threshold, deduplicate, and rank descending."""
    seen: set[int] = set()
    kept: List[CandidateMatch] = []
    for match in sorted(raw.matches, key=lambda m: m.score, reverse=True):
        if match.found_item_id not in valid_ids or match.found_item_id in seen:
            continue
        if match.score < MATCH_CONFIDENCE_THRESHOLD:
            continue
        seen.add(match.found_item_id)
        tier: Literal["high", "medium", "low"]
        if match.score >= 75:
            tier = "high"
        elif match.score >= 55:
            tier = "medium"
        else:
            tier = "low"
        kept.append(
            CandidateMatch(
                found_item_id=match.found_item_id,
                score=int(match.score),
                confidence=tier,
                reason=match.reason.strip()[:400],
            )
        )
        if len(kept) >= MAX_MATCH_RESULTS:
            break

    if not kept:
        return MatchOutput(matches=[], no_likely_matches=True, summary="No likely matches.")
    return MatchOutput(
        matches=kept,
        no_likely_matches=False,
        summary=raw.summary.strip() or f"Found {len(kept)} potential match(es) for admin review.",
    )


def run_openai_responses_match(
    lost_item: Dict[str, Any],
    found_items: Sequence[Dict[str, Any]],
    uploads_dir: Path,
    api_key: str,
    model: str,
    client: Optional[Any] = None,
) -> MatchExecutionResult:
    """Run multimodal matching using the official OpenAI Responses API + Structured Outputs."""
    if not found_items:
        return MatchExecutionResult(
            output=MatchOutput(matches=[], no_likely_matches=True, summary="No likely matches."),
            mode="openai_live",
            model_name=model,
        )

    payload = build_public_matching_payload(
        lost_item=lost_item,
        found_items=found_items,
        uploads_dir=uploads_dir,
        include_images=True,
    )
    input_messages = _build_responses_input(payload)

    instructions = (
        "You are an AI assistant helping a campus Lost-and-Found system suggest possible matches. "
        "Carefully compare the lost item text with each found item's text AND photo. "
        "Only include candidates that are genuinely plausible (score >= 45). "
        "If none match, return matches=[], no_likely_matches=true, and summary='No likely matches.'. "
        "Score 75-100 for strong visual+type+detail alignment, 55-74 for plausible match, 45-54 for weak possibility. "
        "Give a concise, factual reason citing visual or descriptive similarities and any caveats (e.g., date/location). "
        "Never approve claims or instruct users that ownership is confirmed — a human admin always makes the final decision."
    )

    try:
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)

        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=input_messages,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "lost_found_match_result",
                    "strict": True,
                    "schema": MatchOutput.model_json_schema(),
                }
            },
        )
        raw_text = getattr(response, "output_text", None)
        if not raw_text:
            raise MatchingServiceError("OpenAI Responses API returned an empty output.")
        parsed = MatchOutput.model_validate(json.loads(raw_text))
    except MatchingServiceError:
        raise
    except Exception as exc:
        raise MatchingServiceError(f"OpenAI matching failed: {exc}") from exc

    valid_ids = {int(item["id"]) for item in found_items}
    normalized = _normalize_output(parsed, valid_ids)
    return MatchExecutionResult(output=normalized, mode="openai_live", model_name=model)


# ---------------------------------------------------------------------------
# Offline Demo Matching Engine (no API key required; clearly labeled)
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> set[str]:
    """Normalize text to informative lowercase tokens."""
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w for w in words if len(w) >= 3 and w not in _STOPWORDS}


def _detect_categories(text: str) -> set[str]:
    lowered = f" {(text or '').lower()} "
    matched: set[str] = set()
    for category, synonyms in _CATEGORY_GROUPS.items():
        for syn in synonyms:
            if f" {syn} " in lowered or re.search(rf"\b{re.escape(syn)}\b", lowered):
                matched.add(category)
                break
    return matched


def _parse_iso_date(value: str) -> Optional[date]:
    try:
        return date.fromisoformat(str(value)[:10])
    except Exception:
        return None


def run_offline_demo_match(
    lost_item: Dict[str, Any],
    found_items: Sequence[Dict[str, Any]],
) -> MatchExecutionResult:
    """Deterministic local fallback used ONLY when no OpenAI API key is configured.

    Uses only public fields (no private details, messages, or emails) and returns
    the exact same MatchOutput schema as the live OpenAI Responses API path.
    """
    if not found_items:
        return MatchExecutionResult(
            output=MatchOutput(matches=[], no_likely_matches=True, summary="No likely matches."),
            mode="offline_demo",
            model_name="offline-heuristic-v1",
        )

    lost_text = redact_contact_info(
        f"{lost_item.get('item_name', '')} {lost_item.get('description', '')}"
    )
    lost_tokens = _tokenize(lost_text)
    lost_name_tokens = _tokenize(str(lost_item.get("item_name", "")))
    lost_loc_tokens = _tokenize(str(lost_item.get("last_seen_location", "")))
    lost_categories = _detect_categories(lost_text)
    lost_colors = lost_tokens & _COLORS
    lost_dt = _parse_iso_date(str(lost_item.get("date_lost", "")))

    raw_matches: List[CandidateMatch] = []

    for item in found_items:
        found_text = redact_contact_info(
            f"{item.get('item_name', '')} {item.get('description', '')}"
        )
        found_tokens = _tokenize(found_text)
        found_name_tokens = _tokenize(str(item.get("item_name", "")))
        found_loc_tokens = _tokenize(str(item.get("general_location", "")))
        found_categories = _detect_categories(found_text)
        found_colors = found_tokens & _COLORS
        found_dt = _parse_iso_date(str(item.get("date_found", "")))

        shared_categories = lost_categories & found_categories
        shared_colors = lost_colors & found_colors
        shared_name = lost_name_tokens & found_name_tokens
        shared_desc = (lost_tokens & found_tokens) - shared_colors
        shared_loc = lost_loc_tokens & found_loc_tokens

        # Hard category mismatch guard (e.g. violin vs water bottle)
        score = 0
        reasons: List[str] = []

        if shared_categories:
            score += 46
            cats = ", ".join(sorted(shared_categories))
            reasons.append(f"matching item type ({cats})")
        elif shared_name:
            score += min(32, 16 * len(shared_name))
            reasons.append(f"similar title keywords ({', '.join(sorted(shared_name)[:3])})")

        if shared_colors:
            score += min(20, 12 + 4 * (len(shared_colors) - 1))
            reasons.append(f"shared color ({', '.join(sorted(shared_colors)[:3])})")

        if shared_desc:
            score += min(20, 6 * len(shared_desc))
            extra = sorted(shared_desc - shared_name)[:4]
            if extra:
                reasons.append(f"matching descriptive terms ({', '.join(extra)})")

        if shared_loc:
            score += 12
            reasons.append(f"nearby location ({', '.join(sorted(shared_loc)[:3])})")

        if lost_dt and found_dt:
            delta_days = (found_dt - lost_dt).days
            if 0 <= delta_days <= 3:
                score += 8
                reasons.append("found shortly after reported loss date")
            elif 4 <= delta_days <= 14:
                score += 4
                reasons.append("found within two weeks of loss date")
            elif delta_days < -3:
                score -= 10  # Found significantly before it was reported lost

        score = max(0, min(98, score))

        # Require meaningful item-type/keyword overlap to avoid false positives
        if not (shared_categories or len(shared_name) >= 1 or len(shared_desc) >= 2):
            score = min(score, 30)

        if score >= MATCH_CONFIDENCE_THRESHOLD:
            tier: Literal["high", "medium", "low"] = (
                "high" if score >= 75 else "medium" if score >= 55 else "low"
            )
            reason_text = (
                "Offline demo comparison: "
                + ("; ".join(reasons) if reasons else "partial keyword overlap")
                + ". (No photo analysis ran in offline demo mode.)"
            )
            raw_matches.append(
                CandidateMatch(
                    found_item_id=int(item["id"]),
                    score=score,
                    confidence=tier,
                    reason=reason_text,
                )
            )

    prelim = MatchOutput(
        matches=raw_matches,
        no_likely_matches=len(raw_matches) == 0,
        summary=(
            "Offline demo mode: ranked by public text, color, location, and date overlap. "
            "Admin review is required before any claim decision."
            if raw_matches
            else "No likely matches."
        ),
    )
    valid_ids = {int(item["id"]) for item in found_items}
    return MatchExecutionResult(
        output=_normalize_output(prelim, valid_ids),
        mode="offline_demo",
        model_name="offline-heuristic-v1",
    )


def _confidence_tier(score: int) -> Literal["high", "medium", "low"]:
    if score >= 75:
        return "high"
    if score >= 55:
        return "medium"
    return "low"


def _public_item_text(item: Dict[str, Any]) -> str:
    """Combine ONLY public descriptive fields (redacted) for embedding/matching."""
    parts = [
        redact_contact_info(str(item.get("item_name", ""))),
        redact_contact_info(str(item.get("description", ""))),
        redact_contact_info(str(item.get("general_location", "") or item.get("last_seen_location", ""))),
    ]
    return " | ".join(p for p in parts if p)


def run_local_siglip2_match(
    lost_item: Dict[str, Any],
    found_items: Sequence[Dict[str, Any]],
    uploads_dir: Path,
    encoder: Optional[EmbeddingEncoder] = None,
    db_path: Optional[Path | str] = None,
    use_cache: bool = True,
) -> MatchExecutionResult:
    """Rank available found items against a lost-item report using local SigLIP 2 embeddings.

    Compares the lost item's redacted public description against BOTH each found item's
    photo embedding (cross-modal text->image) and public text embedding (text->text),
    strictly on-device with zero paid API calls or data egress.
    """
    if not found_items:
        return MatchExecutionResult(
            output=MatchOutput(matches=[], no_likely_matches=True, summary="No likely matches."),
            mode="local_siglip2",
            model_name=(encoder.model_name if encoder is not None else get_local_ai_model()),
            is_fallback=False,
            fallback_reason="",
        )

    active_encoder = encoder if encoder is not None else get_cached_encoder()
    query_text = _public_item_text(lost_item)
    query_vec = active_encoder.encode_text(query_text)

    lost_loc_tokens = _tokenize(str(lost_item.get("last_seen_location", "")))
    lost_dt = _parse_iso_date(str(lost_item.get("date_lost", "")))

    raw_matches: List[CandidateMatch] = []
    for item in found_items:
        found_text = _public_item_text(item)
        img_vec, txt_vec = get_or_compute_found_embeddings(
            item=item,
            public_text=found_text,
            uploads_dir=uploads_dir,
            encoder=active_encoder,
            db_path=db_path,
            use_cache=use_cache,
        )
        parts: List[str] = []
        weighted_scores: List[Tuple[float, float]] = []

        if img_vec is not None:
            img_sim = cosine_similarity(query_vec, img_vec)
            img_score = similarity_to_score(img_sim, modality="text_to_image")
            weighted_scores.append((img_score, 0.65))
            parts.append(f"photo similarity {img_sim:.2f}")

        if txt_vec is not None:
            txt_sim = cosine_similarity(query_vec, txt_vec)
            txt_score = similarity_to_score(txt_sim, modality="text_to_text")
            weighted_scores.append((txt_score, 0.35))
            parts.append(f"text similarity {txt_sim:.2f}")

        if not weighted_scores:
            continue

        total_w = sum(w for _, w in weighted_scores)
        score = int(round(sum(s * w for s, w in weighted_scores) / total_w))

        # Modest contextual boost for nearby location / plausible date order
        found_loc_tokens = _tokenize(str(item.get("general_location", "")))
        if lost_loc_tokens and (lost_loc_tokens & found_loc_tokens):
            score += 6
            parts.append("nearby campus location")
        found_dt = _parse_iso_date(str(item.get("date_found", "")))
        if lost_dt and found_dt:
            delta_days = (found_dt - lost_dt).days
            if 0 <= delta_days <= 3:
                score += 4
                parts.append("found shortly after loss date")
            elif delta_days < -3:
                score -= 8

        # Always clamp final score consistently AFTER contextual adjustments
        score = max(0, min(98, score))

        if score >= MATCH_CONFIDENCE_THRESHOLD:
            reason_text = (
                f"Local SigLIP 2 AI match ({', '.join(parts)}). "
                "Score is a ranking suggestion only — admin verification required."
            )
            raw_matches.append(
                CandidateMatch(
                    found_item_id=int(item["id"]),
                    score=score,
                    confidence=_confidence_tier(score),
                    reason=reason_text,
                )
            )

    prelim = MatchOutput(
        matches=raw_matches,
        no_likely_matches=len(raw_matches) == 0,
        summary=(
            f"Local SigLIP 2 AI ({active_encoder.model_name}): ranked by photo + public text similarity. "
            "Not proof of ownership — human admin review is required."
            if raw_matches
            else "No likely matches."
        ),
    )
    valid_ids = {int(item["id"]) for item in found_items}
    return MatchExecutionResult(
        output=_normalize_output(prelim, valid_ids),
        mode="local_siglip2",
        model_name=active_encoder.model_name,
        is_fallback=False,
        fallback_reason="",
    )


def search_found_items_multimodal(
    found_items: Sequence[Dict[str, Any]],
    uploads_dir: Path,
    query_text: str = "",
    query_image: Optional[Image.Image] = None,
    preferred_mode: Literal["auto", "local_siglip2", "offline_demo"] = "auto",
    top_k: int = 8,
    min_score: int = 0,
    encoder: Optional[EmbeddingEncoder] = None,
    db_path: Optional[Path | str] = None,
    use_cache: bool = True,
) -> SearchExecutionResult:
    """Search available found items by text description, uploaded photo, or both.

    Returns ONLY privacy-safe public item fields (no finder email/name/notes).
    Always explicitly labels whether results came from Local SigLIP 2 AI or the
    offline heuristic fallback, and includes the not-proof-of-ownership disclaimer.
    """
    clean_query = redact_contact_info((query_text or "").strip())
    has_text = bool(clean_query)
    has_image = query_image is not None

    if has_text and has_image:
        modality = "text+image"
    elif has_image:
        modality = "image"
    elif has_text:
        modality = "text"
    else:
        modality = "empty"

    if not found_items or modality == "empty":
        return SearchExecutionResult(
            results=[],
            mode="local_siglip2" if preferred_mode == "local_siglip2" and encoder else "offline_demo",
            model_name=(encoder.model_name if encoder is not None else "none"),
            is_fallback=False,
            fallback_reason="",
            query_modality=modality,
        )

    fallback_reason = ""
    active_encoder: Optional[EmbeddingEncoder] = None

    if preferred_mode in ("auto", "local_siglip2"):
        if encoder is not None:
            active_encoder = encoder
        else:
            try:
                active_encoder = get_cached_encoder()
            except LocalAIUnavailableError as exc:
                fallback_reason = str(exc)

    # Path 1: Real local SigLIP 2 multimodal search
    if active_encoder is not None:
        q_txt_vec = active_encoder.encode_text(clean_query) if has_text else None
        q_img_vec = active_encoder.encode_image(query_image) if has_image and query_image is not None else None

        scored: List[SearchMatchItem] = []
        for item in found_items:
            pub_text = _public_item_text(item)
            f_img_vec, f_txt_vec = get_or_compute_found_embeddings(
                item=item,
                public_text=pub_text,
                uploads_dir=uploads_dir,
                encoder=active_encoder,
                db_path=db_path,
                use_cache=use_cache,
            )

            parts: List[str] = []
            weighted: List[Tuple[float, float]] = []
            raw_sims: List[float] = []

            if q_img_vec is not None and f_img_vec is not None:
                sim_ii = cosine_similarity(q_img_vec, f_img_vec)
                weighted.append((similarity_to_score(sim_ii, "image_to_image"), 0.70 if has_text else 0.85))
                parts.append(f"visual match {sim_ii:.2f}")
                raw_sims.append(sim_ii)

            if q_img_vec is not None and f_txt_vec is not None:
                sim_it = cosine_similarity(q_img_vec, f_txt_vec)
                weighted.append((similarity_to_score(sim_it, "text_to_image"), 0.15))
                parts.append(f"photo-to-caption {sim_it:.2f}")
                raw_sims.append(sim_it)

            if q_txt_vec is not None and f_img_vec is not None:
                sim_ti = cosine_similarity(q_txt_vec, f_img_vec)
                weighted.append((similarity_to_score(sim_ti, "text_to_image"), 0.55 if not has_image else 0.25))
                parts.append(f"text-to-photo {sim_ti:.2f}")
                raw_sims.append(sim_ti)

            if q_txt_vec is not None and f_txt_vec is not None:
                sim_tt = cosine_similarity(q_txt_vec, f_txt_vec)
                weighted.append((similarity_to_score(sim_tt, "text_to_text"), 0.45 if not has_image else 0.20))
                parts.append(f"text-to-text {sim_tt:.2f}")
                raw_sims.append(sim_tt)

            if not weighted:
                continue

            total_w = sum(w for _, w in weighted)
            score = int(round(sum(s * w for s, w in weighted) / total_w))
            avg_raw = round(sum(raw_sims) / len(raw_sims), 4) if raw_sims else None

            if score < min_score:
                continue

            scored.append(
                SearchMatchItem(
                    found_item_id=int(item["id"]),
                    item_name=str(item.get("item_name", "")),
                    description=redact_contact_info(str(item.get("description", ""))),
                    general_location=redact_contact_info(str(item.get("general_location", ""))),
                    date_found=str(item.get("date_found", "")),
                    photo_filename=str(item.get("photo_filename", "")),
                    status=str(item.get("status", "available")),
                    score=score,
                    confidence=_confidence_tier(score),
                    reason=f"Local SigLIP 2 ({modality}): {', '.join(parts)}.",
                    raw_similarity=avg_raw,
                )
            )

        scored.sort(key=lambda r: (r.score, r.raw_similarity or 0.0), reverse=True)
        return SearchExecutionResult(
            results=scored[: max(1, top_k)],
            mode="local_siglip2",
            model_name=active_encoder.model_name,
            is_fallback=False,
            fallback_reason="",
            query_modality=modality,
        )

    # Path 2: Transparent offline heuristic fallback (text only — never fakes photo vision!)
    if not fallback_reason and preferred_mode == "offline_demo":
        fallback_reason = "Offline heuristic fallback selected explicitly by user."
    if has_image and not has_text:
        img_note = (
            "Photo-only visual search requires the local SigLIP 2 AI model. "
            + (fallback_reason or "Local AI is unavailable.")
        )
        return SearchExecutionResult(
            results=[],
            mode="offline_demo",
            model_name="offline-heuristic-v1",
            is_fallback=True,
            fallback_reason=img_note,
            query_modality=modality,
        )

    if has_image and has_text:
        fallback_reason = (
            (fallback_reason + " " if fallback_reason else "")
            + "Uploaded photo was NOT analyzed in offline fallback mode; ranked using text only."
        )

    pseudo_lost = {
        "item_name": clean_query,
        "description": clean_query,
        "last_seen_location": clean_query,
        "date_lost": "",
    }
    offline_res = run_offline_demo_match(pseudo_lost, found_items)
    id_to_item = {int(i["id"]): i for i in found_items}

    items_out: List[SearchMatchItem] = []
    # Also include lower-scoring keyword overlaps down to min_score for interactive browsing
    if offline_res.output.matches:
        for m in offline_res.output.matches:
            src_item = id_to_item[m.found_item_id]
            items_out.append(
                SearchMatchItem(
                    found_item_id=m.found_item_id,
                    item_name=str(src_item.get("item_name", "")),
                    description=redact_contact_info(str(src_item.get("description", ""))),
                    general_location=redact_contact_info(str(src_item.get("general_location", ""))),
                    date_found=str(src_item.get("date_found", "")),
                    photo_filename=str(src_item.get("photo_filename", "")),
                    status=str(src_item.get("status", "available")),
                    score=int(m.score),
                    confidence=m.confidence,
                    reason=m.reason,
                    raw_similarity=None,
                )
            )
    else:
        q_tokens = _tokenize(clean_query)
        for src_item in found_items:
            t_tokens = _tokenize(_public_item_text(src_item))
            overlap = q_tokens & t_tokens
            if overlap:
                score = min(44, 14 * len(overlap))
                if score >= min_score:
                    items_out.append(
                        SearchMatchItem(
                            found_item_id=int(src_item["id"]),
                            item_name=str(src_item.get("item_name", "")),
                            description=redact_contact_info(str(src_item.get("description", ""))),
                            general_location=redact_contact_info(str(src_item.get("general_location", ""))),
                            date_found=str(src_item.get("date_found", "")),
                            photo_filename=str(src_item.get("photo_filename", "")),
                            status=str(src_item.get("status", "available")),
                            score=score,
                            confidence="low",
                            reason=(
                                f"Offline fallback keyword overlap ({', '.join(sorted(overlap)[:4])}). "
                                "(No photo/AI model ran.)"
                            ),
                            raw_similarity=None,
                        )
                    )
        items_out.sort(key=lambda r: r.score, reverse=True)

    return SearchExecutionResult(
        results=items_out[: max(1, top_k)],
        mode="offline_demo",
        model_name="offline-heuristic-v1",
        is_fallback=True,
        fallback_reason=fallback_reason,
        query_modality=modality,
    )


def find_matches(
    lost_item: Dict[str, Any],
    found_items: Sequence[Dict[str, Any]],
    uploads_dir: Path,
    force_offline: bool = False,
    preferred_mode: Literal["auto", "local_siglip2", "openai_live", "offline_demo"] = "auto",
    local_encoder: Optional[EmbeddingEncoder] = None,
    db_path: Optional[Path | str] = None,
) -> MatchExecutionResult:
    """Select matching engine with transparent provenance and zero silent fallback.

    Default ("auto") priority — free local AI first, no paid API key required:
      1. Local SigLIP 2 (when dependencies/model are available or encoder injected)
      2. Optional OpenAI Responses API (only if OPENAI_API_KEY is configured)
      3. Clearly labeled offline heuristic fallback (with explicit fallback_reason)
    """
    if force_offline or preferred_mode == "offline_demo":
        res = run_offline_demo_match(lost_item=lost_item, found_items=found_items)
        res.is_fallback = True
        res.fallback_reason = (
            "Offline heuristic fallback requested explicitly."
            if preferred_mode == "offline_demo" or force_offline
            else ""
        )
        return res

    if preferred_mode == "openai_live":
        api_key = get_openai_api_key()
        if not api_key:
            raise MatchingServiceError(
                "OpenAI Live mode was selected, but no OPENAI_API_KEY is configured."
            )
        return run_openai_responses_match(
            lost_item=lost_item,
            found_items=found_items,
            uploads_dir=uploads_dir,
            api_key=api_key,
            model=get_openai_model(),
        )

    # Try local SigLIP 2 first (for both "auto" and "local_siglip2")
    local_err = ""
    if local_encoder is not None:
        return run_local_siglip2_match(
            lost_item=lost_item,
            found_items=found_items,
            uploads_dir=uploads_dir,
            encoder=local_encoder,
            db_path=db_path,
        )

    status = get_local_ai_status()
    if status.available:
        try:
            return run_local_siglip2_match(
                lost_item=lost_item,
                found_items=found_items,
                uploads_dir=uploads_dir,
                db_path=db_path,
            )
        except LocalAIUnavailableError as exc:
            local_err = str(exc)
    else:
        local_err = status.reason

    # If user is in auto mode and configured an optional OpenAI key, use OpenAI next
    if preferred_mode == "auto":
        api_key = get_openai_api_key()
        if api_key:
            return run_openai_responses_match(
                lost_item=lost_item,
                found_items=found_items,
                uploads_dir=uploads_dir,
                api_key=api_key,
                model=get_openai_model(),
            )

    # Transparent offline fallback (NEVER disguised as AI output)
    res = run_offline_demo_match(lost_item=lost_item, found_items=found_items)
    res.is_fallback = True
    res.fallback_reason = (
        f"Local SigLIP 2 unavailable ({local_err}). Using offline text/location/date heuristic fallback."
    )
    return res
