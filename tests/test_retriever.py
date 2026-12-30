"""Tests for Chroma similarity retrieval and context formatting."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.ingestion import ingest as ingestion_module
from app.ingestion.ingest import ingest_documents
from app.rag.retriever import Retriever, format_context


@pytest.fixture
def populated_retriever(sample_docs: Path, retriever: Retriever, fake_embedder, monkeypatch):
    monkeypatch.setattr(ingestion_module, "get_embedder", lambda: fake_embedder)
    ingest_documents(sample_docs, collection=retriever.collection, embedder=fake_embedder)
    return retriever


def test_retrieve_ranks_relevant_source_first(populated_retriever: Retriever):
    results = populated_retriever.retrieve("spicy vegetarian food preferences", top_k=2)
    assert len(results) == 2
    assert results[0].source == "profile.md"
    assert results[0].score >= results[1].score


def test_retrieve_filters_by_source(populated_retriever: Retriever):
    results = populated_retriever.retrieve("FastAPI Groq ChromaDB", source="projects.md")
    assert results
    assert all(chunk.source == "projects.md" for chunk in results)


def test_list_sources_counts_chunks(populated_retriever: Retriever):
    sources = populated_retriever.list_sources()
    assert [item["source"] for item in sources] == ["profile.md", "projects.md"]
    assert sum(item["chunks"] for item in sources) == populated_retriever.count()


def test_empty_collection_returns_no_results(retriever: Retriever):
    assert retriever.retrieve("anything") == []
    assert format_context([]) == ""


def test_format_context_includes_citations(populated_retriever: Retriever):
    results = populated_retriever.retrieve("quiet mornings", top_k=1)
    context = format_context(results)
    assert "[1] profile.md" in context
    assert "Preferences" in context
