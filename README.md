# PaperChatBot

A RAG-powered academic chatbot built on the Microsoft Agent Framework. Supports streaming responses and semantic search over a PDF paper library.

## Stack

| Component | Technology |
|-----------|------------|
| Agent Framework | Microsoft Agent Framework |
| LLM | OpenAI GPT-4.1 (configurable) |
| Embeddings | OpenAI text-embedding-3-large |
| Vector Store | Qdrant (local file mode) |
| PDF Parsing | pypdf |
| Backend | FastAPI + SSE streaming |
| Frontend | Vanilla HTML/CSS/JS |

## Project Structure

```
PaperChatBot/
├── app.py            # FastAPI entrypoint
├── rag.py            # Qdrant wrapper + RagContextProvider
├── ingest.py         # PDF ingestion script
├── papers/           # PDF files
├── qdrant_data/      # Vector store data (auto-generated)
├── static/
│   └── index.html    # Chat UI
├── .env              # API keys (do not commit)
├── .env.example      # Environment variable template
└── requirements.txt  # Python dependencies
```

## Quick Start

### 1. Configure environment

```bash
cp .env.example .env
# Fill in your OpenAI API key
```

`.env`:
```
OPENAI_API_KEY=sk-...
OPENAI_CHAT_MODEL_ID=gpt-4.1
```

### 2. Ingest papers

Place PDFs in the `papers/` directory, then run:

```bash
# Ingest entire directory
.venv/bin/python ingest.py papers/

# Ingest a single file
.venv/bin/python ingest.py papers/paper1.pdf

# List indexed papers (server must be stopped first)
.venv/bin/python ingest.py --list
```

> Ingestion uses upsert — re-running on the same file is safe.

### 3. Start the server

**Foreground (development):**
```bash
cd /PaperChatBot
.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000
```

**Background (production):**
```bash
cd /PaperChatBot
nohup .venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000 > server.log 2>&1 &
```

**Stop background server:**
```bash
kill $(lsof -ti:8000)
```

**View logs:**
```bash
tail -f /PaperChatBot/server.log
```

Open `http://<server-ip>:8000` in your browser.


## Adding New Papers

Stop the server, ingest, restart:

```bash
kill $(lsof -ti:8000)
.venv/bin/python ingest.py papers/new_paper.pdf
nohup .venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000 > server.log 2>&1 &
```


# git ingore