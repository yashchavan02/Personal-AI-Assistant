"""Shared test fixtures — deterministic embeddings avoid model downloads in CI."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path

import chromadb
import pytest

from app.rag.retriever import Retriever

TOKEN_RE = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    """Token-hashing embedder: deterministic, overlap-sensitive, zero downloads."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def encode(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in TOKEN_RE.findall(text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = sum(value * value for value in vector) ** 0.5
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]

    def __call__(self, input) -> list[list[float]]:
        return [self.encode(str(text)) for text in input]

    def embed_documents(self, texts) -> list[list[float]]:
        return self(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self.encode(text)


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def collection():
    return chromadb.EphemeralClient().get_or_create_collection(
        name=f"test_{uuid.uuid4().hex[:12]}",
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )


@pytest.fixture
def sample_docs(tmp_path: Path) -> Path:
    docs = tmp_path / "documents"
    docs.mkdir()
    (docs / "profile.md").write_text(
        "# Profile\n\n## Preferences\nAlex prefers quiet mornings and spicy vegetarian food.\n",
        encoding="utf-8",
    )
    (docs / "projects.md").write_text(
        "# Projects\n\n## Personal Assistant\nThe assistant uses FastAPI, Groq, and ChromaDB.\n",
        encoding="utf-8",
    )
    return docs


@pytest.fixture
def retriever(collection, fake_embedder) -> Retriever:
    return Retriever(collection=collection, embedder=fake_embedder)
