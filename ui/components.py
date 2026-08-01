"""Reusable styled UI components."""

import streamlit as st


def inject_custom_css():
    """Inject premium dark-themed CSS with glassmorphism."""
    st.markdown(
        """
        <style>
        /* ── Global ── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        .stApp {
            font-family: 'Inter', sans-serif;
        }

        /* ── Header Banner ── */
        .hero-banner {
            background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
            border-radius: 16px;
            padding: 2rem;
            margin-bottom: 1.5rem;
            border: 1px solid rgba(255, 255, 255, 0.08);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        }

        .hero-banner h1 {
            font-size: 2rem;
            font-weight: 700;
            margin: 0;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-banner p {
            color: rgba(255, 255, 255, 0.6);
            font-size: 0.95rem;
            margin: 0.4rem 0 0 0;
        }

        /* ── Feature Cards ── */
        .feature-row {
            display: flex;
            gap: 0.75rem;
            margin-top: 1rem;
        }

        .feature-card {
            flex: 1;
            background: rgba(255, 255, 255, 0.04);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 1rem;
            text-align: center;
            transition: all 0.3s ease;
        }

        .feature-card:hover {
            background: rgba(255, 255, 255, 0.08);
            border-color: rgba(102, 126, 234, 0.4);
            transform: translateY(-2px);
            box-shadow: 0 4px 20px rgba(102, 126, 234, 0.15);
        }

        .feature-card .emoji {
            font-size: 1.5rem;
            display: block;
            margin-bottom: 0.4rem;
        }

        .feature-card .label {
            color: rgba(255, 255, 255, 0.8);
            font-size: 0.8rem;
            font-weight: 500;
        }

        .feature-card .desc {
            color: rgba(255, 255, 255, 0.4);
            font-size: 0.7rem;
            margin-top: 0.2rem;
        }

        /* ── Chat Styling ── */
        .stChatMessage {
            border-radius: 12px !important;
            border: 1px solid rgba(255, 255, 255, 0.06) !important;
        }

        /* ── Sidebar ── */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.06);
        }

        /* ── Status Badge ── */
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.3rem 0.8rem;
            border-radius: 20px;
            font-size: 0.75rem;
            font-weight: 500;
        }

        .status-badge.active {
            background: rgba(72, 187, 120, 0.15);
            color: #48bb78;
            border: 1px solid rgba(72, 187, 120, 0.3);
        }

        .status-badge.inactive {
            background: rgba(245, 101, 101, 0.15);
            color: #f56565;
            border: 1px solid rgba(245, 101, 101, 0.3);
        }

        /* ── Metric Cards ── */
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 10px;
            padding: 0.8rem;
        }

        /* ── Expander ── */
        .streamlit-expanderHeader {
            font-size: 0.85rem !important;
            color: rgba(255, 255, 255, 0.6) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero():
    """Render the hero banner with feature cards."""
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🧠 Agentic RAG System</h1>
            <p>An autonomous AI agent that reasons, selects tools, and retrieves knowledge to answer your questions.</p>

            <div class="feature-row">
                <div class="feature-card">
                    <span class="emoji">📚</span>
                    <div class="label">Knowledge Base</div>
                    <div class="desc">Chroma Local Vector Store</div>
                </div>
                <div class="feature-card">
                    <span class="emoji">🌐</span>
                    <div class="label">Embeddings</div>
                    <div class="desc">SentenceTransformers</div>
                </div>
                <div class="feature-card">
                    <span class="emoji">🔍</span>
                    <div class="label">Doc Analyzer</div>
                    <div class="desc">Metadata Retrieval</div>
                </div>
                <div class="feature-card">
                    <span class="emoji">⚡</span>
                    <div class="label">LLM</div>
                    <div class="desc">Local Transformers</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(active: bool):
    """Render an active/inactive status badge."""
    if active:
        return '<span class="status-badge active">● Connected</span>'
    return '<span class="status-badge inactive">○ Disconnected</span>'
