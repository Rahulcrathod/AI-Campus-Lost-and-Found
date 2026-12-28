"""Optional REAL pretrained SigLIP 2 model inference test.

Skipped cleanly when torch / transformers / sentencepiece / safetensors are not yet installed
or when model weights cannot be downloaded offline. NEVER fakes a passing result.

Run explicitly once local AI dependencies are installed:
    .venv\\Scripts\\python.exe -m pytest tests/test_local_ai_real_inference.py -v
"""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

from src.local_ai import LocalAIUnavailableError, cosine_similarity, get_cached_encoder, get_local_ai_status


def _make_colored_bottle_image() -> Image.Image:
    img = Image.new("RGB", (224, 224), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([76, 54, 148, 200], radius=16, fill=(22, 48, 128))
    draw.rectangle([94, 34, 130, 56], fill=(25, 25, 30))
    return img


def test_real_siglip2_image_text_inference() -> None:
    status = get_local_ai_status()
    if not status.available:
        pytest.skip(f"Real SigLIP 2 inference skipped: {status.reason} ({status.install_hint})")

    try:
        encoder = get_cached_encoder()
    except LocalAIUnavailableError as exc:
        pytest.skip(f"Real SigLIP 2 model could not be loaded: {exc}")

    img = _make_colored_bottle_image()
    img_vec = encoder.encode_image(img)
    bottle_vec = encoder.encode_text("a navy blue water bottle")
    violin_vec = encoder.encode_text("a purple violin case")

    sim_match = cosine_similarity(img_vec, bottle_vec)
    sim_other = cosine_similarity(img_vec, violin_vec)

    assert img_vec.ndim == 1 and img_vec.size >= 512
    assert sim_match > sim_other, f"Expected bottle ({sim_match:.4f}) > violin ({sim_other:.4f})"
