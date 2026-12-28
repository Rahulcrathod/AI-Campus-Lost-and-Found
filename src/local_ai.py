"""Optional local pretrained image-text matching using SigLIP 2 (no paid API key required).

Inspired by the SigLIP 2 shared-embedding approach referenced in:
https://github.com/shivam-de-bug/campus-lost-found

Supports two local CPU/GPU backends automatically (zero paid API calls, zero data egress):
  1. ONNX Runtime backend (PREFERRED on Windows 11 / Python 3.14):
     Uses Microsoft-signed `onnxruntime` + `tokenizers` + `huggingface_hub` with quantized
     `onnx-community/siglip2-base-patch16-224-ONNX` (~412 MB total, fast CPU inference).
  2. PyTorch + Transformers backend (optional fallback if ONNX Runtime is absent):
     Uses `google/siglip2-base-patch16-224` (~1.5 GB FP32 weights).

If neither backend can run, callers receive an explicit unavailable status and reason so
the application can transparently fall back to the offline heuristic matcher without ever
presenting fallback output as AI output.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np
from PIL import Image

from src.config import DEFAULT_LOCAL_ONNX_REPO, get_local_ai_model
from src.db import connect, transaction
from src.security import resolve_safe_photo_path

_MODEL_LOCK = threading.Lock()
_CACHED_ENCODER: Optional["EmbeddingEncoder"] = None
_CACHED_MODEL_KEY: Optional[str] = None
_TORCH_PROBE_CACHE: Optional[Tuple[bool, str, str]] = None


class EmbeddingEncoder(Protocol):
    """Protocol implemented by SigLIP 2 ONNX/PyTorch encoders and unit-test mock encoders."""

    model_name: str

    def encode_image(self, image: Image.Image) -> np.ndarray:
        """Return a 1D L2-normalized float32 embedding for an RGB PIL image."""
        ...

    def encode_text(self, text: str) -> np.ndarray:
        """Return a 1D L2-normalized float32 embedding for a public text query."""
        ...


@dataclass(frozen=True)
class LocalAIStatus:
    """Explicit runtime availability report for local pretrained AI matching."""

    available: bool
    model_name: str
    backend: str
    device: str
    reason: str
    install_hint: str


class LocalAIUnavailableError(RuntimeError):
    """Raised when local SigLIP 2 inference is requested but cannot run."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return (arr / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [-1, 1] for two 1D vectors."""
    va = _l2_normalize(a)
    vb = _l2_normalize(b)
    if va.size == 0 or vb.size == 0 or va.shape != vb.shape:
        return 0.0
    return float(np.clip(np.dot(va, vb), -1.0, 1.0))


def similarity_to_score(
    sim: float,
    modality: str = "text_to_image",
) -> int:
    """Map raw SigLIP 2 cosine similarity into an intuitive 0-100 ranking score.

    SigLIP 2 cosine similarities live in a tighter range than lexical word overlap:
    - Image-to-image matches: ~0.45 (weak) to ~0.92 (very strong).
    - Text-to-image matches:  ~0.04 (weak) to ~0.26 (very strong) for zero-shot SigLIP 2.
    - Text-to-text matches:   ~0.25 (weak) to ~0.85 (very strong).
    """
    if modality == "image_to_image":
        lo, hi = 0.45, 0.92
    elif modality == "text_to_image":
        # Empirically calibrated on quantized SigLIP 2 ONNX zero-shot campus photos:
        # unrelated queries < 0.06, matching items ~0.09 - 0.15+
        lo, hi = 0.045, 0.155
    elif modality == "text_to_text":
        lo, hi = 0.35, 0.90
    else:
        lo, hi = 0.12, 0.55

    scaled = (sim - lo) / (hi - lo)
    return int(round(max(0.0, min(1.0, scaled)) * 100.0))


def _probe_onnx_backend() -> Tuple[bool, str, str]:
    missing = [
        pkg for pkg in ("onnxruntime", "tokenizers", "huggingface_hub")
        if importlib.util.find_spec(pkg) is None
    ]
    if missing:
        return False, "none", f"Missing ONNX package(s): {', '.join(missing)}."
    try:
        import onnxruntime as ort  # type: ignore

        providers = ort.get_available_providers()
        device = "cuda" if "CUDAExecutionProvider" in providers else "cpu"
        return True, device, "Ready (ONNX Runtime)"
    except Exception as exc:
        return False, "none", f"ONNX Runtime failed to initialize: {exc}"


def _probe_torch_backend() -> Tuple[bool, str, str]:
    """Probe PyTorch once per process (torch raises if re-imported after a failed DLL load)."""
    global _TORCH_PROBE_CACHE
    if _TORCH_PROBE_CACHE is not None:
        return _TORCH_PROBE_CACHE

    missing = [
        pkg for pkg in ("torch", "transformers", "sentencepiece", "safetensors")
        if importlib.util.find_spec(pkg) is None
    ]
    if missing:
        _TORCH_PROBE_CACHE = (
            False,
            "none",
            f"Missing optional PyTorch package(s): {', '.join(missing)}.",
        )
        return _TORCH_PROBE_CACHE

    try:
        import torch  # type: ignore

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _TORCH_PROBE_CACHE = (True, device, "Ready (PyTorch)")
    except Exception as exc:
        _TORCH_PROBE_CACHE = (False, "none", f"PyTorch failed to initialize: {exc}")
    return _TORCH_PROBE_CACHE


def get_local_ai_status(model_name: Optional[str] = None) -> LocalAIStatus:
    """Inspect whether local SigLIP 2 ONNX (preferred) or PyTorch backend is ready."""
    hint = "pip install -r requirements-local-ai.txt"
    onnx_ok, onnx_dev, onnx_msg = _probe_onnx_backend()
    if onnx_ok:
        return LocalAIStatus(
            available=True,
            model_name=model_name or DEFAULT_LOCAL_ONNX_REPO,
            backend="siglip2-onnx",
            device=onnx_dev,
            reason="Ready for local quantized SigLIP 2 ONNX inference (free, no API key required).",
            install_hint=hint,
        )

    torch_ok, torch_dev, torch_msg = _probe_torch_backend()
    if torch_ok:
        return LocalAIStatus(
            available=True,
            model_name=model_name or get_local_ai_model(),
            backend="siglip2-transformers",
            device=torch_dev,
            reason="Ready for local pretrained SigLIP 2 PyTorch inference (free, no API key required).",
            install_hint=hint,
        )

    return LocalAIStatus(
        available=False,
        model_name=model_name or DEFAULT_LOCAL_ONNX_REPO,
        backend="none",
        device="none",
        reason=f"{onnx_msg} | {torch_msg}",
        install_hint=hint,
    )


class SigLIP2OnnxEncoder:
    """Lightweight quantized SigLIP 2 encoder powered by Microsoft-signed ONNX Runtime."""

    def __init__(self, repo_id: str = DEFAULT_LOCAL_ONNX_REPO) -> None:
        onnx_ok, onnx_dev, onnx_msg = _probe_onnx_backend()
        if not onnx_ok:
            raise LocalAIUnavailableError(onnx_msg)

        import onnxruntime as ort  # type: ignore
        from huggingface_hub import hf_hub_download  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        self.model_name = repo_id
        self.device = onnx_dev
        try:
            vision_path = hf_hub_download(repo_id, "onnx/vision_model_quantized.onnx")
            text_path = hf_hub_download(repo_id, "onnx/text_model_quantized.onnx")
            tok_path = hf_hub_download(repo_id, "tokenizer.json")
            pre_path = hf_hub_download(repo_id, "preprocessor_config.json")
        except Exception as exc:
            raise LocalAIUnavailableError(
                f"Could not download/locate SigLIP 2 ONNX files for '{repo_id}': {exc}"
            ) from exc

        try:
            pre_cfg = json.loads(Path(pre_path).read_text(encoding="utf-8"))
        except Exception:
            pre_cfg = {}

        size_cfg = pre_cfg.get("size") or {}
        self._img_h = int(size_cfg.get("height", 224))
        self._img_w = int(size_cfg.get("width", 224))
        self._mean = np.array(pre_cfg.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(1, 3, 1, 1)
        self._std = np.array(pre_cfg.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(1, 3, 1, 1)

        self._tokenizer = Tokenizer.from_file(tok_path)
        self._tokenizer.enable_truncation(max_length=64)
        pad_id = self._tokenizer.token_to_id("<pad>")
        if pad_id is None:
            pad_id = 0
        self._tokenizer.enable_padding(length=64, pad_id=int(pad_id), pad_token="<pad>")

        providers = ["CPUExecutionProvider"]
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._vision_sess = ort.InferenceSession(vision_path, sess_opts=sess_opts, providers=providers)
        self._text_sess = ort.InferenceSession(text_path, sess_opts=sess_opts, providers=providers)
        self._vision_in = self._vision_sess.get_inputs()[0].name
        self._text_in_names = [inp.name for inp in self._text_sess.get_inputs()]

    def _pick_embedding(self, outputs: List[np.ndarray]) -> np.ndarray:
        """Select the pooled 2D [batch, dim] embedding tensor from ONNX outputs."""
        for out in outputs:
            arr = np.asarray(out, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[0] == 1:
                return _l2_normalize(arr[0])
        # Fallback: mean-pool last output
        arr = np.asarray(outputs[-1], dtype=np.float32)
        if arr.ndim == 3:
            return _l2_normalize(arr.mean(axis=1)[0])
        return _l2_normalize(arr)

    def encode_image(self, image: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB").resize((self._img_w, self._img_h), Image.Resampling.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]  # NCHW
        arr = (arr - self._mean) / self._std
        outs = self._vision_sess.run(None, {self._vision_in: arr.astype(np.float32)})
        return self._pick_embedding(outs)

    def encode_text(self, text: str) -> np.ndarray:
        clean = (text or "").strip().lower() or "campus item"
        enc = self._tokenizer.encode(clean)
        input_ids = np.array([enc.ids], dtype=np.int64)
        feed: Dict[str, Any] = {}
        for name in self._text_in_names:
            if name == "input_ids":
                feed[name] = input_ids
            elif name == "attention_mask":
                feed[name] = np.array([enc.attention_mask], dtype=np.int64)
            elif name == "token_type_ids":
                feed[name] = np.zeros_like(input_ids, dtype=np.int64)
        outs = self._text_sess.run(None, feed)
        return self._pick_embedding(outs)


class SigLIP2Encoder:
    """Optional PyTorch + Transformers SigLIP 2 encoder (used if ONNX backend unavailable)."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or get_local_ai_model()
        torch_ok, torch_dev, torch_msg = _probe_torch_backend()
        if not torch_ok:
            raise LocalAIUnavailableError(torch_msg)

        import torch  # type: ignore
        from transformers import AutoModel, AutoProcessor  # type: ignore

        self._torch = torch
        self.device = torch_dev
        try:
            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name).to(self.device)
            self._model.eval()
        except Exception as exc:
            raise LocalAIUnavailableError(
                f"Could not load local model '{self.model_name}': {exc}"
            ) from exc

    def _to_numpy_norm(self, feat: Any) -> np.ndarray:
        vec = feat.detach().cpu().float().numpy().reshape(-1)
        return _l2_normalize(vec)

    def encode_image(self, image: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB")
        inputs = self._processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.no_grad():
            features = self._model.get_image_features(**inputs)
            if not hasattr(features, "detach") and hasattr(features, "pooler_output"):
                features = features.pooler_output
        return self._to_numpy_norm(features)

    def encode_text(self, text: str) -> np.ndarray:
        clean = (text or "").strip() or "campus item"
        inputs = self._processor(
            text=[clean],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.no_grad():
            features = self._model.get_text_features(**inputs)
            if not hasattr(features, "detach") and hasattr(features, "pooler_output"):
                features = features.pooler_output
        return self._to_numpy_norm(features)


def get_cached_encoder(model_name: Optional[str] = None) -> EmbeddingEncoder:
    """Return a process-level singleton SigLIP 2 encoder (prefers ONNX Runtime)."""
    global _CACHED_ENCODER, _CACHED_MODEL_KEY
    status = get_local_ai_status(model_name)
    if not status.available:
        raise LocalAIUnavailableError(f"{status.reason} Install with: {status.install_hint}")

    key = f"{status.backend}:{status.model_name}"
    with _MODEL_LOCK:
        if _CACHED_ENCODER is None or _CACHED_MODEL_KEY != key:
            if status.backend == "siglip2-onnx":
                _CACHED_ENCODER = SigLIP2OnnxEncoder(repo_id=status.model_name)
            else:
                _CACHED_ENCODER = SigLIP2Encoder(model_name=status.model_name)
            _CACHED_MODEL_KEY = key
        return _CACHED_ENCODER


def _item_content_hash(item: Dict[str, Any], public_text: str) -> str:
    raw = f"{item.get('photo_filename', '')}|{public_text}".encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:24]


def _serialize_vec(vec: Optional[np.ndarray]) -> Optional[bytes]:
    if vec is None:
        return None
    return np.asarray(vec, dtype=np.float32).tobytes()


def _deserialize_vec(blob: Optional[bytes]) -> Optional[np.ndarray]:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


def get_or_compute_found_embeddings(
    item: Dict[str, Any],
    public_text: str,
    uploads_dir: Path,
    encoder: EmbeddingEncoder,
    db_path: Optional[Path | str] = None,
    use_cache: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load cached image/text embeddings for a found item from SQLite, computing if stale/missing."""
    found_id = int(item["id"])
    content_hash = _item_content_hash(item, public_text)
    model_name = encoder.model_name

    if use_cache:
        try:
            conn = connect(db_path)
            try:
                row = conn.execute(
                    """
                    SELECT image_embedding, text_embedding, content_hash
                    FROM item_embeddings
                    WHERE found_item_id = ? AND model_name = ?
                    """,
                    (found_id, model_name),
                ).fetchone()
            finally:
                conn.close()
            if row is not None and row["content_hash"] == content_hash:
                img_v = _deserialize_vec(row["image_embedding"])
                txt_v = _deserialize_vec(row["text_embedding"])
                if img_v is not None or txt_v is not None:
                    return img_v, txt_v
        except Exception:
            pass

    img_vec: Optional[np.ndarray] = None
    photo_name = str(item.get("photo_filename") or "")
    if photo_name:
        try:
            photo_path = resolve_safe_photo_path(photo_name, uploads_dir)
            if photo_path.exists():
                with Image.open(photo_path) as im:
                    img_vec = encoder.encode_image(im.convert("RGB"))
        except Exception:
            img_vec = None

    txt_vec: Optional[np.ndarray] = None
    if public_text.strip():
        txt_vec = encoder.encode_text(public_text)

    try:
        with transaction(db_path) as conn:
            exists = conn.execute(
                "SELECT 1 FROM found_items WHERE id = ?",
                (found_id,),
            ).fetchone()
            if exists is not None:
                conn.execute(
                    """
                    INSERT INTO item_embeddings (
                        found_item_id, model_name, image_embedding, text_embedding, content_hash, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(found_item_id, model_name) DO UPDATE SET
                        image_embedding = excluded.image_embedding,
                        text_embedding = excluded.text_embedding,
                        content_hash = excluded.content_hash,
                        updated_at = excluded.updated_at
                    """,
                    (
                        found_id,
                        model_name,
                        _serialize_vec(img_vec),
                        _serialize_vec(txt_vec),
                        content_hash,
                        _utc_now_iso(),
                    ),
                )
    except Exception:
        pass

    return img_vec, txt_vec
