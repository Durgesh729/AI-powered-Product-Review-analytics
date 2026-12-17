"""
Sentence Embedding Engine

Generates dense L2-normalized semantic embeddings using local Sentence-Transformer
`all-MiniLM-L6-v2` (via HuggingFace `transformers` + PyTorch) completely offline when
cached, with an automatic TF-IDF + SVD dense fallback if neural weights are absent.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from utils.config import get_embedding_model_name
from utils.helpers import get_logger

logger = get_logger(__name__)


class EmbeddingEngine:
    """Unified dense text embedding generator with neural-first & TF-IDF fallback."""

    def __init__(self, model_name: str | None = None, allow_download: bool = False):
        self.model_name = model_name or get_embedding_model_name()
        self.allow_download = allow_download
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._tfidf_fallback: TfidfVectorizer | None = None
        self._svd_fallback: TruncatedSVD | None = None
        self.backend_label = "Uninitialized"
        self.embedding_dim = 384
        self._load_backend()

    def _load_backend(self):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=not self.allow_download
            )
            self._model = AutoModel.from_pretrained(
                self.model_name, local_files_only=not self.allow_download
            )
            self._model.eval()
            self.embedding_dim = int(self._model.config.hidden_size)
            self.backend_label = f"MiniLM Neural ({self.model_name.split('/')[-1]})"
            logger.info("Initialized embedding backend: %s", self.backend_label)
            return
        except Exception as exc:
            logger.warning("Neural embedder unavailable (%s); using TF-IDF dense fallback.", exc)
            self._model = None
            self._tokenizer = None
            self.backend_label = "TF-IDF + SVD Dense Fallback"

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode a list of texts into an L2-normalized float32 matrix of shape (N, D)."""
        clean_texts = [str(t or "").strip() or "empty" for t in texts]
        if not clean_texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        if self._model is not None and self._tokenizer is not None:
            return self._encode_neural(clean_texts, batch_size=batch_size)
        return self._encode_tfidf_fallback(clean_texts)

    def _encode_neural(self, texts: list[str], batch_size: int = 64, max_length: int = 160) -> np.ndarray:
        torch = self._torch
        n = len(texts)
        if n == 1:
            with torch.inference_mode():
                enc = self._tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                out = self._model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                summed = (out.last_hidden_state * mask).sum(dim=1)
                counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled = summed / counts
                return torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy().astype(np.float32)

        # Length-sort inputs so batches pad minimally, cutting CPU attention FLOPs ~3x
        order = sorted(range(n), key=lambda i: len(texts[i]))
        out_vecs = np.zeros((n, self.embedding_dim), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                idxs = order[start : start + batch_size]
                batch = [texts[i] for i in idxs]
                enc = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                out = self._model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                summed = (out.last_hidden_state * mask).sum(dim=1)
                counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled = summed / counts
                normed = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy().astype(np.float32)
                for pos, orig_i in enumerate(idxs):
                    out_vecs[orig_i] = normed[pos]
        return out_vecs

    def _encode_tfidf_fallback(self, texts: list[str]) -> np.ndarray:
        if self._tfidf_fallback is None:
            self._tfidf_fallback = TfidfVectorizer(ngram_range=(1, 2), max_features=4000)
            sparse = self._tfidf_fallback.fit_transform(texts)
            n_comp = min(128, max(2, min(sparse.shape) - 1))
            if n_comp >= 2 and sparse.shape[1] >= 2:
                self._svd_fallback = TruncatedSVD(n_components=n_comp, random_state=42)
                dense = self._svd_fallback.fit_transform(sparse)
            else:
                dense = sparse.toarray()
        else:
            sparse = self._tfidf_fallback.transform(texts)
            dense = (
                self._svd_fallback.transform(sparse)
                if self._svd_fallback is not None
                else sparse.toarray()
            )
        normed = normalize(dense, norm="l2").astype(np.float32)
        self.embedding_dim = int(normed.shape[1]) if normed.ndim == 2 else 0
        return normed

