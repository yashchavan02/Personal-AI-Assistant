"""Sentence Transformers embeddings and ChromaDB collection access."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from sentence_transformers import SentenceTransformer

from app.config import settings


class SentenceTransformerEmbeddings(EmbeddingFunction[Documents]):
    """Local embedding function backed by a Sentence Transformers model.

    The model is loaded lazily on the first call so that startup and CLI
    commands stay fast when embeddings are not needed.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def __call__(self, input: Documents) -> Embeddings:
        texts = [str(text) for text in input]
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self([text])[0]

    def name(self) -> str:
        return f"sentence_transformers:{self.model_name}"


@lru_cache(maxsize=4)
def get_embedder(model_name: str | None = None) -> SentenceTransformerEmbeddings:
    return SentenceTransformerEmbeddings(model_name)


def get_collection(
    persist_dir: str | None = None,
    collection_name: str | None = None,
    embedder: SentenceTransformerEmbeddings | None = None,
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
