"""Tests for the FastAPI REST endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.agents.assistant import AssistantResponse
from app.ingestion import ingest as ingestion_module
from app.ingestion.ingest import ingest_documents
from app.rag.retriever import Retriever


class StubAssistant:
    configured = True

    def answer(self, question, history=None, top_k=None):
        assert history is not None
        return AssistantResponse(
            answer=f"Stub answer to: {question}",
            sources=[
                {
                    "source": "documents/profile.md",
                    "heading": "Preferences",
                    "score": 0.87,
                    "snippet": "Alex prefers quiet mornings.",
                }
            ],
        )


@pytest.fixture
def client(sample_docs: Path, retriever: Retriever, fake_embedder, monkeypatch) -> TestClient:
    monkeypatch.setattr(ingestion_module.settings, "documents_dir", sample_docs)
    monkeypatch.setattr(ingestion_module, "get_embedder", lambda: fake_embedder)
    ingest_documents(sample_docs, collection=retriever.collection, embedder=fake_embedder)
    monkeypatch.setattr(main_module, "get_retriever", lambda: retriever)
    monkeypatch.setattr(main_module, "get_assistant", lambda: StubAssistant())
    return TestClient(main_module.app)


def test_health(client: TestClient):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["files"] == 2
    assert body["chunks"] > 0
    assert body["llm_configured"] is True


def test_documents_and_search(client: TestClient):
    docs = client.get("/api/documents").json()["documents"]
    assert {d["source"] for d in docs} == {"profile.md", "projects.md"}

    results = client.get("/api/search", params={"q": "spicy vegetarian", "top_k": 1}).json()["results"]
    assert len(results) == 1
    assert results[0]["source"] == "profile.md"
    assert 0 <= results[0]["score"] <= 1


def test_chat_returns_answer_and_sources(client: TestClient):
    response = client.post(
        "/api/chat",
        json={
            "message": "What does Alex like?",
            "history": [{"role": "user", "content": "Hi"}],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Stub answer to: What does Alex like?"
    assert body["sources"][0]["source"] == "documents/profile.md"


def test_chat_returns_503_without_groq_key(client: TestClient, monkeypatch):
    from app.agents.assistant import PersonalAssistant

    unconfigured = PersonalAssistant(retriever=main_module.get_retriever(), groq_api_key=None)
    monkeypatch.setattr(main_module, "get_assistant", lambda: unconfigured)
    response = client.post("/api/chat", json={"message": "Hello"})
    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_ingest_endpoint(client: TestClient):
    response = client.post("/api/ingest")
    assert response.status_code == 200
    body = response.json()
    assert body["files"] == 2
    assert body["chunks"] > 0


def test_chat_rate_limit_is_per_ip(client: TestClient, monkeypatch):
    monkeypatch.setattr(main_module.settings, "rate_limit_chat_per_minute", 2)
    main_module.chat_limiter.reset()
    ip_a = TestClient(main_module.app, client=("203.0.113.10", 5000))
    ip_b = TestClient(main_module.app, client=("198.51.100.20", 5000))

    assert ip_a.post("/api/chat", json={"message": "One"}).status_code == 200
    assert ip_a.post("/api/chat", json={"message": "Two"}).status_code == 200
    limited = ip_a.post(
        "/api/chat",
        json={"message": "Three"},
        headers={"Origin": "http://127.0.0.1:5173"},
    )
    assert limited.status_code == 429
    assert "Too many requests" in limited.json()["detail"]
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:5173"
    assert ip_b.post("/api/chat", json={"message": "Other IP"}).status_code == 200


def test_ingest_rate_limit(client: TestClient, monkeypatch):
    monkeypatch.setattr(main_module.settings, "rate_limit_ingest_per_minute", 1)
    main_module.ingest_limiter.reset()
    assert client.post("/api/ingest").status_code == 200
    assert client.post("/api/ingest").status_code == 429


def test_rate_limit_trust_proxy_flag(client: TestClient, monkeypatch):
    monkeypatch.setattr(main_module.settings, "rate_limit_chat_per_minute", 1)
    main_module.chat_limiter.reset()
    headers = {"X-Forwarded-For": "203.0.113.99"}

    # Untrusted proxy: header is ignored, so the first call consumes the real IP's bucket.
    monkeypatch.setattr(main_module.settings, "rate_limit_trust_proxy", False)
    assert client.post("/api/chat", json={"message": "One"}, headers=headers).status_code == 200
    assert client.post("/api/chat", json={"message": "Two"}).status_code == 429

    # Trusted proxy: X-Forwarded-For selects the bucket.
    main_module.chat_limiter.reset()
    monkeypatch.setattr(main_module.settings, "rate_limit_trust_proxy", True)
    assert client.post("/api/chat", json={"message": "One"}, headers=headers).status_code == 200
    assert (
        client.post(
            "/api/chat",
            json={"message": "Two"},
            headers={"X-Forwarded-For": "203.0.113.100"},
        ).status_code
        == 200
    )
    assert client.post("/api/chat", json={"message": "Three"}, headers=headers).status_code == 429
