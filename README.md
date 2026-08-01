# 🧠 Agentic RAG System

An **Advanced Agentic Retrieval-Augmented Generation** system built with clean architecture. The AI agent autonomously reasons about queries, selects the right tools, and retrieves knowledge from a vector database or the web.

## Architecture

```
User Query → ReAct Agent → Thinks → Picks Tool → Observes → Answer
                               │
                    ┌──────────┼──────────┐
                    ▼          ▼          ▼
              📚 Knowledge  🌐 Web     🔍 Document
              Base Search   Search     Analyzer
              (Pinecone)   (Tavily)   (Metadata)
```

## Tech Stack (100% Free)

| Component | Technology |
|-----------|-----------|
| LLM | Local Transformers (`google/flan-t5-small`) |
| Embeddings | SentenceTransformers (`all-MiniLM-L6-v2`, local) |
| Vector DB | Chroma local store |
| Web Search | None |
| Agent | LangChain ReAct Agent |
| UI | Streamlit |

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
# Edit .env with your API keys

# 4. Run the app
streamlit run app.py
```

## Project Structure

```
├── app.py              # Streamlit entry point
├── config/
│   └── settings.py     # Environment & constants
├── core/
│   ├── agent.py        # ReAct agent + 3 tools
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── llm.py
│   ├── rag_chain.py
│   ├── text_splitter.py
│   └── vector_store.py
├── ui/
│   ├── chat.py         # Chat interface
│   ├── components.py   # Styled components
│   └── sidebar.py      # Config panel
└── data/
    └── tedx.csv        # TEDx talks dataset
```

## How It Works

1. **Ingest**: Upload CSV data → chunked → embedded → stored in Pinecone
2. **Query**: User asks a question via the chat interface
3. **Reason**: Agent uses ReAct (Reason + Act) to decide which tool to use
4. **Retrieve**: Searches knowledge base first, falls back to web if needed
5. **Answer**: Agent synthesizes information and responds with sources

## API Keys (Free Tiers)

- **Groq**: [console.groq.com](https://console.groq.com) — free, fast LLM inference
- **Pinecone**: [app.pinecone.io](https://app.pinecone.io) — free serverless vector DB
- **Tavily**: [tavily.com](https://tavily.com) — 1000 free API calls/month
