"""FastAPI REST API for the personal assistant."""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import settings
from app.errors import LLMNotConfiguredError
from app.ingestion.ingest import IngestResult, ingest_documents
from app.rag.retriever import Retriever
from app.rate_limit import RateLimiter, enforce_rate_limit


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()


@lru_cache(maxsize=1)
def get_assistant():
    # Defer LangChain/Groq imports until the first /api/chat request to keep
    # startup memory low on 512 MiB hosts.
    from app.agents.assistant import PersonalAssistant

    return PersonalAssistant(retriever=get_retriever())


chat_limiter = RateLimiter()
ingest_limiter = RateLimiter()


async def chat_rate_limit(request: Request) -> None:
    enforce_rate_limit(request, chat_limiter, settings.rate_limit_chat_per_minute)


async def ingest_rate_limit(request: Request) -> None:
    enforce_rate_limit(request, ingest_limiter, settings.rate_limit_ingest_per_minute)


@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever = get_retriever()
    if settings.auto_ingest and retriever.count() == 0 and settings.documents_dir.is_dir():
        ingest_documents(collection=retriever.collection)
    yield


app = FastAPI(title="Portfolio Assistant API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_origin_regex=settings.cors_origin_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant|human|ai)$")
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceItem(BaseModel):
    source: str
    heading: str = ""
    score: float
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    chunks: int
    files: int
    embedding_model: str
    llm_model: str
    llm_configured: bool


class DocumentItem(BaseModel):
    source: str
    chunks: int


class DocumentsResponse(BaseModel):
    documents: list[DocumentItem]


class IngestResponse(BaseModel):
    files: int
    chunks: int
    deleted: int


class SearchResult(BaseModel):
    source: str
    heading: str
    score: float
    text: str


class SearchResponse(BaseModel):
    results: list[SearchResult]


@app.exception_handler(LLMNotConfiguredError)
async def llm_not_configured_handler(request, exc: LLMNotConfiguredError):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/health", response_model=HealthResponse)
@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    retriever = get_retriever()
    sources = retriever.list_sources()
    return HealthResponse(
        status="ok",
        chunks=retriever.count(),
        files=len(sources),
        embedding_model=settings.embedding_model,
        llm_model=settings.groq_model,
        llm_configured=get_assistant().configured,
    )


@app.post("/api/chat", response_model=ChatResponse, dependencies=[Depends(chat_rate_limit)])
def chat(request: ChatRequest) -> ChatResponse:
    response = get_assistant().answer(
        question=request.message,
        history=[m.model_dump() for m in request.history],
        top_k=request.top_k,
    )
    return ChatResponse(
        answer=response.answer,
        sources=[SourceItem(**source) for source in response.sources],
    )


@app.get("/api/documents", response_model=DocumentsResponse)
def documents() -> DocumentsResponse:
    return DocumentsResponse(documents=get_retriever().list_sources())


@app.post("/api/ingest", response_model=IngestResponse, dependencies=[Depends(ingest_rate_limit)])
def reindex() -> IngestResponse:
    retriever = get_retriever()
    result: IngestResult = ingest_documents(collection=retriever.collection)
    return IngestResponse(
        files=result.files,
        chunks=result.chunks,
        deleted=result.deleted,
    )


@app.get("/api/search", response_model=SearchResponse)
def search(
    q: str = Query(min_length=1),
    top_k: int = Query(default=settings.top_k, ge=1, le=20),
    source: str | None = None,
) -> SearchResponse:
    chunks = get_retriever().retrieve(q, top_k=top_k, source=source)
    return SearchResponse(
        results=[
            SearchResult(
                source=c.source,
                heading=c.heading,
                score=c.score,
                text=c.text,
            )
            for c in chunks
        ]
    )
