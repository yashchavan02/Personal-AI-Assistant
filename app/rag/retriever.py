"""Similarity retrieval over the ingested personal documents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import chromadb

from app.config import settings
from app.rag.embeddings import (
    SentenceTransformerEmbeddings,
    get_collection,
    get_embedder,
)


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    heading: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        collection: chromadb.api.models.Collection.Collection | None = None,
        embedder: SentenceTransformerEmbeddings | None = None,
    ) -> None:
        self.embedder = embedder or get_embedder()
        self.collection = collection or get_collection(embedder=self.embedder)

    def count(self) -> int:
        return self.collection.count()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        source: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return the most similar chunks, ordered by descending cosine similarity."""
        if self.collection.count() == 0 or not query.strip():
            return []

        limit = min(max(top_k or settings.top_k, 1), self.collection.count())
        where = {"source": source} if source else None
        query_embedding = self.embedder.embed_query(query)
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=limit,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        chunks: list[RetrievedChunk] = []
        for text, metadata, distance in zip(documents, metadatas, distances):
            meta = metadata or {}
            chunks.append(
                RetrievedChunk(
                    text=text or "",
                    source=str(meta.get("source", "unknown")),
                    heading=str(meta.get("heading", "")),
                    score=round(1.0 - float(distance), 4),
                    metadata=meta,
                )
            )
        return chunks

    def list_sources(self) -> list[dict[str, Any]]:
        """Return indexed source files with their chunk counts."""
        data = self.collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for metadata in data.get("metadatas") or []:
            source = str((metadata or {}).get("source", "unknown"))
            counts[source] = counts.get(source, 0) + 1
        return [
            {"source": source, "chunks": count}
            for source, count in sorted(counts.items(), key=lambda item: item[0])
        ]


def format_context(chunks: list[RetrievedChunk], max_chars: int = 6000) -> str:
    """Render retrieved chunks as a compact, citation-friendly context block."""
    parts: list[str] = []
    total = 0
    for index, chunk in enumerate(chunks, start=1):
        header = f"[{index}] {chunk.source}"
        if chunk.heading:
            header += f" ({chunk.heading})"
        block = f"{header}\n{chunk.text}"
        if total + len(block) > max_chars and parts:
            break
        parts.append(block)
        total += len(block)
    return "\n\n---\n\n".join(parts)
