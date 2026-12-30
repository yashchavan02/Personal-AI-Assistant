"""Load markdown notes from `documents/` into ChromaDB with local embeddings."""

from __future__ import annotations

import argparse
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb

from app.config import settings
from app.rag.embeddings import (
    SentenceTransformerEmbeddings,
    get_collection,
    get_embedder,
)

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
BATCH_SIZE = 64
SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt"}


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    heading: str
    chunk_index: int


@dataclass(frozen=True)
class IngestResult:
    files: int
    chunks: int
    deleted: int


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading path, body) pairs, keeping heading context."""
    text = HTML_COMMENT_RE.sub("", text)
    headings: dict[int, str] = {}
    current_title = ""
    body_lines: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush() -> None:
        body = "\n".join(body_lines).strip()
        if body:
            sections.append((current_title, body))
        body_lines.clear()

    for line in text.splitlines():
        match = HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            for existing_level in list(headings):
                if existing_level >= level:
                    del headings[existing_level]
            headings[level] = title
            current_title = " > ".join(headings[level] for level in sorted(headings))
        else:
            body_lines.append(line)

    flush()
    return sections


def split_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph and word boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    overlap = min(max(chunk_overlap, 0), max(chunk_size - 1, 0))
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            search_from = start + max(chunk_size // 2, 1)
            cut = max(text.rfind("\n\n", search_from, end), text.rfind(" ", search_from, end))
            if cut > start:
                end = cut

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break

        next_start = max(start + 1, end - overlap)
        space = text.find(" ", next_start, end)
        if space != -1 and space + 1 < end:
            next_start = space + 1
        start = next_start

    return chunks


def chunk_document(
    text: str,
    source: str,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[Chunk]:
    """Turn one document into stable-id chunks with source/heading metadata."""
    chunks: list[Chunk] = []
    for heading, body in split_sections(text):
        for part in split_with_overlap(body, chunk_size, chunk_overlap):
            embedded_text = f"{heading}\n{part}" if heading else part
            chunk_index = len(chunks)
            chunk_id = hashlib.sha256(
                f"{source}\0{chunk_index}\0{embedded_text}".encode("utf-8")
            ).hexdigest()[:32]
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=embedded_text,
                    source=source,
                    heading=heading,
                    chunk_index=chunk_index,
                )
            )
    return chunks


def delete_collection_if_exists(client: chromadb.api.ClientAPI, name: str) -> None:
    """Delete a collection if present, tolerating both old and new Chroma error types."""
    try:
        client.delete_collection(name)
    except (ValueError, chromadb.errors.NotFoundError):
        pass


def ingest_documents(
    documents_dir: Path | str | None = None,
    collection: chromadb.api.models.Collection.Collection | None = None,
    embedder: SentenceTransformerEmbeddings | None = None,
    rebuild: bool = False,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> IngestResult:
    """Chunk, embed, and upsert every supported document; prune removed chunks."""
    docs_path = Path(documents_dir or settings.documents_dir)
    embedder = embedder or get_embedder()

    if collection is None:
        if rebuild:
            client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
            delete_collection_if_exists(client, settings.chroma_collection)
        collection = get_collection(embedder=embedder)
    elif rebuild:
        raise ValueError("rebuild=True is only supported when using the default persistent collection")

    files = sorted(
        p for p in docs_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    desired_ids: list[str] = []

    for file in files:
        source = file.relative_to(docs_path).as_posix()
        chunks = chunk_document(
            file.read_text(encoding="utf-8"),
            source=source,
            chunk_size=chunk_size or settings.chunk_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
        )
        if not chunks:
            continue

        metadatas = [
            {
                "source": c.source,
                "heading": c.heading,
                "chunk_index": c.chunk_index,
                "char_count": len(c.text),
            }
            for c in chunks
        ]
        for offset in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[offset : offset + BATCH_SIZE]
            vectors = embedder.embed_documents([c.text for c in batch])
            collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                embeddings=vectors,
                metadatas=metadatas[offset : offset + BATCH_SIZE],
            )
        desired_ids.extend(c.id for c in chunks)

    existing_ids = set(collection.get(include=[])["ids"])
    stale_ids = sorted(existing_ids - set(desired_ids))
    for offset in range(0, len(stale_ids), BATCH_SIZE):
        collection.delete(ids=stale_ids[offset : offset + BATCH_SIZE])

    return IngestResult(files=len(files), chunks=len(desired_ids), deleted=len(stale_ids))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest local markdown notes into ChromaDB.")
    parser.add_argument("--documents-dir", type=Path, default=settings.documents_dir)
    parser.add_argument("--persist-dir", type=Path, default=settings.chroma_persist_dir)
    parser.add_argument("--collection", default=settings.chroma_collection)
    parser.add_argument("--rebuild", action="store_true", help="Delete and recreate the collection")
    args = parser.parse_args()

    if args.rebuild or str(args.persist_dir) != str(settings.chroma_persist_dir) or args.collection != settings.chroma_collection:
        client = chromadb.PersistentClient(path=str(args.persist_dir))
        if args.rebuild:
            delete_collection_if_exists(client, args.collection)
        collection = client.get_or_create_collection(
            name=args.collection,
            embedding_function=get_embedder(),
            metadata={"hnsw:space": "cosine"},
        )
        result = ingest_documents(args.documents_dir, collection=collection)
    else:
        result = ingest_documents(args.documents_dir, rebuild=args.rebuild)

    print(f"Indexed {result.chunks} chunks from {result.files} files ({result.deleted} removed).")


if __name__ == "__main__":
    main()
