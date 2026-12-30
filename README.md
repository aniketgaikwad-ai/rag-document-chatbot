# RAG Document Chatbot

Chat with your PDFs and docs — a Retrieval-Augmented Generation (RAG) chatbot
built with **FastAPI, LangChain, ChromaDB and Hugging Face embeddings** that
answers questions **only from your uploaded documents**, with cited sources,
and says *"I don't know"* when the answer isn't in them.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat&logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6B35?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Features

- **Upload PDF, DOCX, TXT or Markdown** — text is extracted with page numbers
  preserved, chunked with overlap, embedded, and indexed in ChromaDB.
- **Grounded answers with citations** — every answer comes back with the
  source passages it was based on (`[handbook.pdf, page 3]`).
- **No hallucinated filler** — if retrieval finds nothing relevant, the API
  returns an honest "I don't know" without even calling the LLM.
- **Runs without a paid key for retrieval** — embeddings use a local
  Hugging Face sentence-transformers model (`all-MiniLM-L6-v2`).
- **Bring your own LLM** — any OpenAI-compatible endpoint (OpenAI, vLLM,
  LM Studio, ...) or a local Ollama model, configured purely via environment
  variables. With no LLM configured, `/ask` returns a clear `503` plus the
  retrieved sources instead of a fake answer.
- **Per-session isolation & chat history** — each session's documents and
  conversation stay separate; sessions can be listed and deleted.
- **Streamlit demo UI** that talks to the API over HTTP, like a real frontend.
- **Docker support** — one command brings up API + UI.
- **Tested** — unit/API tests cover chunking, document parsing, retrieval,
  grounding, session isolation, and the no-LLM error path, using mocks so the
  suite runs offline with no model downloads.

## Architecture

```mermaid
flowchart LR
    subgraph Client
        UI[Streamlit UI]
        API_CLIENT[API client / curl]
    end

    subgraph Backend["FastAPI backend (app/)"]
        UPLOAD["POST /documents/upload"]
        ASK["POST /ask"]
        PARSE[Document parsing<br/>PDF · DOCX · TXT]
        CHUNK[Recursive chunking<br/>with overlap + metadata]
        EMBED[Embeddings<br/>sentence-transformers]
        RETRIEVE[Similarity retrieval<br/>+ relevance threshold]
        PROMPT[Grounded prompt<br/>cite sources, no outside facts]
        LLM[LLM via LangChain<br/>OpenAI-compatible or Ollama]
    end

    DB[(ChromaDB<br/>persistent vectors)]

    UI --> UPLOAD
    UI --> ASK
    API_CLIENT --> UPLOAD
    API_CLIENT --> ASK
    UPLOAD --> PARSE --> CHUNK --> EMBED --> DB
    ASK --> EMBED
    ASK --> RETRIEVE --> DB
    RETRIEVE -->|relevant chunks| PROMPT --> LLM
    RETRIEVE -->|nothing relevant| DONTKNOW["I don't know<br/>(no LLM call)"]
    LLM --> ANSWER[Answer + cited sources]
```

**Ingestion:** upload → extract text per page → split into overlapping chunks
(source/page metadata kept) → embed locally → store in ChromaDB, scoped to the
caller's session.

**Question answering:** embed the question → retrieve the top-k most similar
chunks from that session → drop anything below the similarity threshold → if
nothing survives, answer "I don't know" → otherwise prompt the LLM with only
those passages and strict grounding/citation rules → return answer + sources.

## Tech Stack

| Layer | Technology |
| --- | --- |
| API | FastAPI, Pydantic, Uvicorn |
| RAG orchestration | LangChain (chat models), custom chunking/retrieval |
| Embeddings | Hugging Face sentence-transformers (`all-MiniLM-L6-v2`, local) |
| Vector store | ChromaDB (persistent, cosine similarity) |
| LLM | Any OpenAI-compatible endpoint, or local Ollama |
| Document parsing | pypdf, python-docx |
| Demo UI | Streamlit |
| Packaging | Docker, docker-compose |
| Tests | pytest, FastAPI TestClient |

## Quick Start

### Option A — Docker (API + UI)

```bash
git clone https://github.com/aniket6001/rag-document-chatbot.git
cd rag-document-chatbot
cp .env.example .env   # optionally configure an LLM (see below)
docker compose up --build
```

- API + interactive docs: http://localhost:8000/docs
- Streamlit UI: http://localhost:8501

### Option B — Local Python

```bash
git clone https://github.com/aniket6001/rag-document-chatbot.git
cd rag-document-chatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # optionally configure an LLM (see below)

# Terminal 1 — API
uvicorn app.main:app --reload --port 8000

# Terminal 2 — demo UI
streamlit run ui/app.py
```

> First run downloads the embedding model (~90 MB) from Hugging Face and
> caches it locally. After that, ingestion and retrieval work fully offline.

### Configuring an LLM

Uploads and retrieval work with no key at all. To get generated answers,
set **one** of these in `.env`:

```bash
# OpenAI (or any OpenAI-compatible endpoint via LLM_BASE_URL)
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=sk-your-key-here

# — or — local Ollama (https://ollama.com), no key needed
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1
```

With `LLM_PROVIDER=none` (the default), `POST /ask` returns `503` with an
explanation and the retrieved sources — the app never fabricates an answer.

## Try It

A fictional sample handbook is included in
[`sample_data/sample_company_handbook.txt`](sample_data/sample_company_handbook.txt)
(sample data, written for this demo). Upload it in the UI, or via the API:

```bash
# 1. Check the API is up
curl http://localhost:8000/health

# 2. Upload the sample document
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@sample_data/sample_company_handbook.txt" \
  -F "session_id=demo"

# 3. Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days of paid annual leave do employees get?", "session_id": "demo"}'
```

Example response (with an LLM configured):

```json
{
  "session_id": "demo",
  "answer": "Full-time employees receive 18 days of paid annual leave per year [sample_company_handbook.txt].",
  "grounded": true,
  "sources": [
    {
      "source": "sample_company_handbook.txt",
      "page": null,
      "snippet": "2. Leave Policy Full-time employees receive 18 days of paid annual leave per year, plus public holidays...",
      "score": 0.62
    }
  ]
}
```

Example questions to try with the sample handbook:

- "How many days of sick leave are there?"
- "How many days per week can I work remotely?"
- "What is the home office stipend?"
- "What is the company's revenue?" → *"I don't know"* (not in the document)

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status and active configuration |
| `POST` | `/documents/upload` | Upload + index a PDF/DOCX/TXT/MD file (`file`, `session_id`) |
| `GET` | `/documents?session_id=...` | List documents indexed in a session |
| `POST` | `/ask` | Ask a question: `{question, session_id}` → answer + sources |
| `GET` | `/sessions/{id}/history` | Chat history for a session |
| `DELETE` | `/sessions/{id}` | Delete a session's documents and history |
| `POST` | `/sessions` | Create a new session id |

Full interactive documentation (Swagger UI) is served at `/docs`.

## Configuration

All settings come from environment variables — see
[`.env.example`](.env.example) for the full list. Highlights:

| Variable | Default | Purpose |
| --- | --- | --- |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `VECTOR_STORE` | `chroma` | `chroma` (persistent) or `memory` (ephemeral demo) |
| `LLM_PROVIDER` | `none` | `none`, `openai`, or `ollama` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunking parameters (characters) |
| `RETRIEVAL_TOP_K` | `4` | Chunks retrieved per question |
| `MIN_SIMILARITY` | `0.25` | Below this, the bot says "I don't know" |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |

## Project Structure

```
rag-document-chatbot/
├── app/
│   ├── main.py          # FastAPI app + routes (injectable for tests)
│   ├── config.py        # Environment-based settings
│   ├── documents.py     # PDF/DOCX/TXT text extraction
│   ├── chunking.py      # Recursive chunking with overlap + metadata
│   ├── embeddings.py    # sentence-transformers embedder
│   ├── vectorstore.py   # ChromaDB store (+ in-memory store for tests)
│   ├── llm.py           # LangChain LLM providers (OpenAI-compatible, Ollama)
│   ├── rag.py           # Ingest / retrieve / grounded answering
│   └── schemas.py       # API request/response models
├── ui/
│   └── app.py           # Streamlit demo UI (HTTP client of the API)
├── tests/               # pytest suite (offline, mocked LLM/embeddings)
├── sample_data/         # Fictional sample handbook for the demo
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Running Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The suite uses a deterministic fake embedder and a fake LLM, so it runs in
seconds with no downloads, keys, or network access.

## Design Decisions

- **Local embeddings by default** — retrieval works offline and free; swapping
  in an API embedding provider only means implementing the small `Embedder`
  interface in `app/embeddings.py`.
- **Threshold before generation** — relevance is checked *before* the LLM is
  called, which both prevents hallucinations on out-of-scope questions and
  saves tokens.
- **Session-scoped retrieval** — chunks carry a `session_id`, and every query
  filters on it, so one user's documents can never answer another's question.
- **Honest failure modes** — unsupported files (`415`), unparseable/empty
  documents (`422`), oversized uploads (`413`), and missing LLM config
  (`503` with retrieved sources) all fail loudly and specifically.

## Roadmap

- [ ] Streaming answers (Server-Sent Events)
- [ ] Hybrid search (BM25 + vector) and a reranker
- [ ] Multi-document collections with per-document filtering
- [ ] Conversation-aware query rewriting for follow-up questions
- [ ] OCR support for scanned PDFs
- [ ] Authentication and per-user document libraries

## Author

**Aniket Gaikwad** — Generative AI Developer (Python, LangChain, RAG, LLMs, FastAPI)

- GitHub: [github.com/aniket6001](https://github.com/aniket6001)
- LinkedIn: [linkedin.com/in/aniket-web](https://www.linkedin.com/in/aniket-web/)

## License

[MIT](LICENSE)
