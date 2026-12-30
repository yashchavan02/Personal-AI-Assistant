"""Local ONNX all-MiniLM-L6-v2 embeddings and ChromaDB collection access."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from app.config import ROOT_DIR, settings

# Keep the ~80 MB ONNX model inside the project tree so build artifacts can be
# carried into the runtime container on hosts with ephemeral home directories.
DEFAULT_ONNX_MODEL_DIR = ROOT_DIR / "storage" / "onnx_models" / "all-MiniLM-L6-v2"


class ONNXMiniLMEmbeddings(EmbeddingFunction[Documents]):
    """all-MiniLM-L6-v2 embeddings via ONNX Runtime, without importing PyTorch.

    Produces the same 384-dim normalized vectors as sentence-transformers'
    all-MiniLM-L6-v2 while using a fraction of the memory (~200 MB vs ~450 MB+).
    """

    def __init__(self, model_name: str | None = None) -> None:
        resolved = model_name or settings.embedding_model
        if resolved != "sentence-transformers/all-MiniLM-L6-v2":
            raise ValueError(f"Unsupported embedding model for ONNX backend: {resolved}")
        self.model_name = resolved
        self._model: ONNXMiniLM_L6_V2 | None = None

    @property
    def model(self) -> ONNXMiniLM_L6_V2:
        if self._model is None:
            model_dir = Path(os.getenv("ONNX_MODEL_DIR", str(DEFAULT_ONNX_MODEL_DIR)))
            ONNXMiniLM_L6_V2.DOWNLOAD_PATH = model_dir
            self._model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
        return self._model

    def __call__(self, input: Documents) -> Embeddings:
        texts = [str(text) for text in input]
        if not texts:
            return []
        return [vector.tolist() for vector in self.model(texts)]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self([text])[0]

    def name(self) -> str:
        return f"onnx:{self.model_name}"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> ONNXMiniLMEmbeddings:
        return ONNXMiniLMEmbeddings(model_name=config.get("model_name"))


# Backwards-compatible alias for existing imports and type hints.
SentenceTransformerEmbeddings = ONNXMiniLMEmbeddings


@lru_cache(maxsize=4)
def get_embedder(model_name: str | None = None) -> ONNXMiniLMEmbeddings:
    return ONNXMiniLMEmbeddings(model_name)


def get_collection(
    persist_dir: str | None = None,
    collection_name: str | None = None,
    embedder: ONNXMiniLMEmbeddings | None = None,
) -> chromadb.api.models.Collection.Collection:
    """Return the persistent Chroma collection used by ingestion and retrieval."""
    path = persist_dir or str(settings.chroma_persist_dir)
    name = collection_name or settings.chroma_collection
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=name,
        embedding_function=embedder or get_embedder(),
        metadata={"hnsw:space": "cosine"},
    )
