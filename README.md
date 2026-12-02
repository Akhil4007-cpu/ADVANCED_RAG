# 🧠 Agentic RAG System

An **Agentic Retrieval-Augmented Generation** system with a clean, local-first architecture. The agent retrieves relevant context from a local vector index and synthesizes an answer using either a local Transformers model (fallback) or GROQ.

## Architecture

```
User Query → RAG Agent → Semantic Retrieval → LLM → Answer with Sources
```

## Tech Stack (100% Free, Local-First)

| Component | Technology |
|-----------|-----------|
| LLM | Local `google/flan-t5-small` via Transformers, with GROQ fallback |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local) |
| Vector Store | Local numpy semantic index (`data/semantic_index/`) |
| Web Search | None |
| Agent | Retrieval + answer generation agent |
| UI | Streamlit |
| Data Loading | CSV, TXT, MD, DOC, DOCX, XLS, XLSX |

## Quick Start

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up environment variables
cp .env.example .env
# Edit .env with your GROQ_API_KEY (optional; local LLM used otherwise)

# 4. Run the app
streamlit run app.py
```

## Project Structure

```
├── app.py              # Streamlit entry point
├── config/
│   ├── __init__.py
│   └── settings.py     # Environment & constants
├── core/
│   ├── __init__.py
│   ├── agent.py        # Retrieval agent
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── llm.py          # GROQ + local LLM
│   ├── text_splitter.py
│   └── vector_store.py # Semantic index + search
├── ui/
│   ├── __init__.py
│   ├── chat.py
│   ├── components.py   # Styled components
│   └── sidebar.py      # Config & ingestion panel
├── data/
│   ├── tedx.csv        # TEDx talks dataset
│   └── semantic_index/ # Generated vector index (gitignored)
├── tests/              # pytest test suite
├── .env.example        # Copy to .env and fill in values
├── .gitignore
├── requirements.txt
└── README.md
```

## How It Works

1. **Ingest**: Load a document (CSV/TXT/MD/DOC/DOCX/XLS/XLSX) → split into chunks → embed → save to the local semantic index.
2. **Query**: User asks a question via the Streamlit UI.
3. **Retrieve**: Agent embeds the query, computes cosine similarity against the indexed chunks, and returns the top-k matches.
4. **Answer**: The LLM (GROQ or local flan-t5-small) synthesizes an answer from the retrieved context, with sources and similarity scores displayed.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | (empty) | If set, GROQ is used for answer generation |
| `GROQ_MODEL` | `compound-beta-mini` | GROQ model name |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `LLM_MODEL` | `google/flan-t5-small` | Local LLM fallback |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `LLM_MAX_TOKENS` | `256` | Max answer tokens |
| `CHUNK_SIZE` | `250` | Text chunk size (tokens) |
| `CHUNK_OVERLAP` | `50` | Chunk overlap (tokens) |

## Tests

```bash
pytest tests/
```
