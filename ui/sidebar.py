"""Sidebar — Configuration panel with index stats, ingestion, and namespace picker."""

import streamlit as st
from config.settings import DEFAULT_NAMESPACE, CSV_PATH


def render_sidebar():
    """Render the sidebar configuration panel."""
    with st.sidebar:
        # ── Logo & Title ──
        st.markdown(
            """
            <div style="text-align:center; padding: 1rem 0;">
                <h1 style="margin:0; font-size:1.8rem;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;">
                    🧠 Agentic RAG
                </h1>
                <p style="color: #888; font-size: 0.85rem; margin-top: 0.3rem;">
                    Advanced Retrieval-Augmented Generation
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        st.markdown("### ⚙️ Settings")
        st.caption("Semantic retrieval mode: GROQ embeddings + local documents. Upload TXT, CSV, MD, DOC, DOCX, XLS, or XLSX.")

        uploaded_file = st.file_uploader(
            "Upload custom document",
            type=["csv", "txt", "md", "doc", "docx", "xls", "xlsx"],
        )
        if st.button("Ingest Data (Chunk & Embed)", use_container_width=True):
            _ingest_data(DEFAULT_NAMESPACE, None, uploaded_file)

        _render_index_stats()
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    return DEFAULT_NAMESPACE


def _render_index_stats():
    """Show local Chroma collection statistics."""
    from core.vector_store import get_index_stats

    stats = get_index_stats()
    if stats:
        total = stats.get("total_vector_count", 0)
        namespace = stats.get("collection_name", "main")

        col1, col2 = st.columns(2)
        col1.metric("Vectors", f"{total:,}")
        col2.metric("Collection", namespace)

        if total == 0:
            st.caption("No documents ingested yet.")
    else:
        st.info("No local collection found yet. Ingest documents to start.")


def _ingest_data(namespace, max_docs, uploaded_file):
    """Handle document ingestion."""
    import os
    import tempfile
    from core.document_loader import load_documents
    from core.vector_store import ingest_documents

    with st.spinner("Loading & chunking documents..."):
        try:
            if uploaded_file is not None:
                # Preserve the uploaded file extension for format detection.
                suffix = os.path.splitext(uploaded_file.name)[1].lower() or ".txt"
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name
                    docs = load_documents(tmp_path)
                finally:
                    if tmp_path is not None:
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass
            else:
                if not os.path.exists(CSV_PATH):
                    st.error(f"Default dataset not found at `{CSV_PATH}`. Please upload a CSV.")
                    return
                docs = load_documents(CSV_PATH)

            display_count = len(docs) if max_docs is None else min(len(docs), max_docs)
            with st.spinner(f"Chunking & embedding {display_count} docs to semantic local search store..."):
                n_chunks = ingest_documents(docs, namespace=namespace, max_docs=max_docs)

            st.success(f"✅ Ingested **{n_chunks}** chunks into `{namespace}`")
            st.rerun()

        except Exception as e:
            st.error(f"Ingestion failed: {e}")
