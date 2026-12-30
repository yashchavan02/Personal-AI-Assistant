# Portfolio Assistant — Backend

FastAPI + LangChain (`create_agent`) + Groq + ONNX all-MiniLM-L6-v2 + ChromaDB backend for the portfolio capsule assistant.

## Structure

```
backend/
├── app/
│   ├── main.py              # FastAPI routes (/api/chat, /api/ingest, /api/health, ...)
│   ├── config.py            # Settings loaded from backend/.env
│   ├── agents/assistant.py  # Third-person portfolio agent prompt + LangChain tool agent
│   ├── rag/                 # ONNX MiniLM embeddings (no PyTorch) + ChromaDB retriever
│   └── ingestion/ingest.py  # Markdown chunking, <!-- comment --> stripping, indexing CLI
├── documents/               # Public markdown knowledge base about you
├── storage/chroma_db/       # Persistent local ChromaDB data
├── tests/                   # Offline pytest suite
├── pyproject.toml
├── .env                     # Secrets + OWNER_NAME / OWNER_ROLE / OWNER_CONTACT (not committed)
└── .env.example
```

## Setup & run

From this `backend/` folder:

```bash
# Use the included venv (or create your own with python -m venv venv)
python -m venv venv
venv\Scripts\activate            # Windows PowerShell
# source venv/bin/activate       # macOS/Linux

python -m pip install -e ".[dev]"
copy .env.example .env           # then edit .env: GROQ_API_KEY, OWNER_NAME, OWNER_ROLE, OWNER_CONTACT
```

Start the API server:

```bash
python -m uvicorn app.main:app --reload --port 8000
```

- API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`

## Managing knowledge documents

1. Put only **public-safe** markdown files in `documents/` — anything here can be retrieved and answered to website visitors.
2. Use `<!-- ... -->` for private editor notes; they are stripped before embedding.
3. Re-index after editing:
   ```bash
   python -m app.ingestion.ingest
   # or via HTTP:
   # Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/ingest
   ```

`OWNER_NAME`, `OWNER_ROLE`, and `OWNER_CONTACT` in `.env` control the agent's third-person persona. Restart uvicorn after editing `.env` (or use `--reload`).

## Tests

Run from `backend/`:

```bash
python -m pytest
```

Tests run offline using a deterministic fake embedder and ephemeral Chroma collections.
