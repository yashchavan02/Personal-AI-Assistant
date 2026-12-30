"""Tests for markdown chunking and Chroma ingestion."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.ingestion import ingest as ingestion_module
from app.ingestion.ingest import chunk_document, ingest_documents, split_sections, split_with_overlap


def test_split_sections_tracks_heading_hierarchy():
    sections = split_sections("# Top\nIntro\n\n## Child\nDetails\n### Grandchild\nMore\n")
    assert [title for title, _ in sections] == [
        "Top",
        "Top > Child",
        "Top > Child > Grandchild",
    ]
    assert "Details" in sections[1][1]


def test_split_sections_strips_html_comments():
    sections = split_sections("# Bio\n<!-- private editor note -->\nPublic bio text\n")
    body = sections[0][1]
    assert "Public bio text" in body
    assert "private editor note" not in body


def test_split_with_overlap_keeps_overlapping_tail():
    text = " ".join(f"word{i}" for i in range(40))
    chunks = split_with_overlap(text, chunk_size=80, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 80 for chunk in chunks)
    first_words = set(chunks[0].split())
    second_words = set(chunks[1].split())
    assert first_words & second_words


def test_chunk_document_produces_stable_ids_and_metadata():
    text = "# Profile\n\n## Preferences\nAlex likes tea and quiet mornings.\n"
    first = chunk_document(text, source="profile.md", chunk_size=50, chunk_overlap=10)
    second = chunk_document(text, source="profile.md", chunk_size=50, chunk_overlap=10)
    assert first == second
    assert first[0].source == "profile.md"
    assert first[0].heading == "Profile > Preferences"
    assert "Preferences" in first[0].text


def test_ingest_upserts_and_prunes_removed_files(
    sample_docs: Path, collection, fake_embedder, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(ingestion_module, "get_embedder", lambda: fake_embedder)
    result = ingest_documents(sample_docs, collection=collection, embedder=fake_embedder)
    assert result.files == 2
    assert result.chunks >= 2
    assert collection.count() == result.chunks

    (sample_docs / "projects.md").unlink()
    updated = ingest_documents(sample_docs, collection=collection, embedder=fake_embedder)
    assert updated.files == 1
    assert updated.deleted > 0
    sources = {meta["source"] for meta in collection.get(include=["metadatas"])["metadatas"]}
    assert sources == {"profile.md"}
