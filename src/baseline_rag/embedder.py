from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from dotenv import load_dotenv
load_dotenv()

@dataclass
class EmbedderConfig:
    # If you want OpenAI embeddings:
    openai_model: str = "text-embedding-3-large"
    # If you want local sentence-transformers embeddings:
    st_model: str = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def embed(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # type: ignore
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.array(vecs, dtype=np.float32)


class OpenAIEmbedder(Embedder):
    def __init__(self, model_name: str):
        from openai import OpenAI  # type: ignore
        self.client = OpenAI()
        self.model_name = model_name

    def embed(self, texts: List[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model_name, input=texts)
        vecs = [d.embedding for d in resp.data]
        arr = np.array(vecs, dtype=np.float32)
        arr = _l2_normalize(arr)
        return arr


class AzureOpenAIEmbedder(Embedder):
    def __init__(self):
        from openai import AzureOpenAI  # type: ignore

        self.client = AzureOpenAI(
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ["AZURE_OPENAI_API_VERSION"],
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        )
        self.deployment = os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"]

    def embed(self, texts: List[str]) -> np.ndarray:
        resp = self.client.embeddings.create(
            model=self.deployment,
            input=texts,
        )
        vecs = [d.embedding for d in resp.data]
        arr = np.array(vecs, dtype=np.float32)
        return _l2_normalize(arr)


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def get_default_embedder(cfg: Optional[EmbedderConfig] = None) -> Embedder:
    if os.getenv("AZURE_OPENAI_API_KEY"):
        return AzureOpenAIEmbedder()

    cfg = cfg or EmbedderConfig()

    # Prefer local embeddings if installed
    try:
        return SentenceTransformerEmbedder(cfg.st_model)
    except Exception:
        pass

    # Fallback to OpenAI if key exists
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIEmbedder(cfg.openai_model)

    raise RuntimeError(
        "No embedder available. Install sentence-transformers OR set OPENAI_API_KEY and install openai."
    )
