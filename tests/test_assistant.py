"""Tests for the LangChain agent wiring without calling Groq."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.agents.assistant import (
    LLMNotConfiguredError,
    PersonalAssistant,
    build_system_prompt,
    to_langchain_messages,
)
from app.ingestion import ingest as ingestion_module
from app.ingestion.ingest import ingest_documents
from app.rag.retriever import Retriever


class FakeToolModel(BaseChatModel):
    """Emits one retrieval tool call, then a final answer using the tool result."""

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling"

    def bind_tools(self, tools, **kwargs: Any):
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager=None,
        **kwargs: Any,
    ) -> ChatResult:
        if isinstance(messages[-1], ToolMessage):
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content=f"Answer from notes: {messages[-1].content[:80]}")
                    )
                ]
            )
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "search_personal_documents",
                                "args": {"query": "meeting preferences"},
                                "id": "call_1",
                                "type": "tool_call",
                            }
                        ],
                    )
                )
            ]
        )


def test_build_system_prompt_uses_owner_name_third_person():
    prompt = build_system_prompt("Jane Doe", "ML Engineer", "jane@example.com")
    assert "Jane Doe" in prompt
    assert "Jane" in prompt
    assert "third person" in prompt
    assert "jane@example.com" in prompt


def test_to_langchain_messages_filters_and_truncates():
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": "  "},
    ]
    messages = to_langchain_messages(history)
    assert [(type(m).__name__, m.content) for m in messages] == [
        ("HumanMessage", "Hello"),
        ("AIMessage", "Hi"),
    ]


def test_assistant_calls_retrieval_tool_and_returns_sources(
    sample_docs: Path, retriever: Retriever, fake_embedder, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(ingestion_module, "get_embedder", lambda: fake_embedder)
    ingest_documents(sample_docs, collection=retriever.collection, embedder=fake_embedder)

    assistant = PersonalAssistant(
        retriever=retriever,
        groq_api_key="gsk_test_key",
        model="fake-model",
    )
    monkeypatch.setattr(assistant, "_llm", lambda: FakeToolModel())

    response = assistant.answer("When does Alex prefer meetings?", history=[])
    assert "Answer from notes" in response.answer
    assert "profile.md" in response.answer
    assert response.sources
    assert any(source["source"] == "profile.md" for source in response.sources)
    assert {source["source"] for source in response.sources} <= {"profile.md", "projects.md"}
    assert all(0 <= source["score"] <= 1 for source in response.sources)


def test_assistant_requires_configured_key(retriever: Retriever):
    assistant = PersonalAssistant(retriever=retriever, groq_api_key=None)
    with pytest.raises(LLMNotConfiguredError, match="GROQ_API_KEY"):
        assistant.answer("Hello")
