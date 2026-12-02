"""Agentic RAG — local Streamlit app using Chroma and Transformers."""

import streamlit as st

from ui.components import inject_custom_css, render_hero
from ui.sidebar import render_sidebar
from config.settings import CSV_PATH, USE_GROQ

from core.agent import build_agent
from core.vector_store import get_vectorstore, ingest_documents
from core.document_loader import load_documents


def main():
    # ── Page Config (must be first Streamlit call) ──
    st.set_page_config(
        page_title="Agentic RAG",
        layout="wide",
    )

    # ── Inject Styles ──
    inject_custom_css()

    # ── Sidebar ──
    namespace = render_sidebar()

    # ── Initialize Session State ──
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "query" not in st.session_state:
        st.session_state.query = ""

    def set_query(q):
        st.session_state.query = q

    # ── Ensure knowledge base is ingested ──
    loaded = get_vectorstore(namespace)
    if loaded is None:
        with st.spinner("Building semantic chunk index for the first time..."):
            docs = load_documents(CSV_PATH)
            ingest_documents(docs, namespace=namespace)

    render_hero()

    st.markdown("#### 🔎 Search your uploaded document collection (semantic embeddings)")

    query = st.text_input("Enter a query to search your uploaded documents", value=st.session_state.query)

    if query:
        try:
            agent = build_agent(namespace)
            answer, sources = agent.query(query)

            # Persist chat history
            st.session_state.messages.append({"role": "user", "content": query})
            st.session_state.messages.append({"role": "assistant", "content": answer})

            st.markdown("#### 🧠 Generated Answer")
            st.write(answer)

            if sources:
                st.markdown("#### 📌 Sources")
                for source in sources:
                    st.markdown(f"- **{source['title']}** — score: {source['score']:.3f}")

            # Clear so the query isn't re-processed on the next rerun.
            st.session_state.query = ""

        except Exception as e:
            st.error(f"Search failed: {e}")
            st.session_state.query = ""

    if not query:
        st.markdown("#### 💡 Try asking:")
        cols = st.columns(3)
        prompts = [
            "What did Al Gore talk about?",
            "What is the danger of a single story?",
            "Do schools kill creativity?",
        ]
        for col, p in zip(cols, prompts):
            if col.button(p, use_container_width=True, on_click=set_query, args=(p,)):
                pass

    # ── Render chat history ──
    if st.session_state.messages:
        st.markdown("---")
        st.markdown("#### 💬 Chat History")
        for msg in st.session_state.messages:
            role = msg["role"]
            with st.chat_message(role, avatar="🧑‍💻" if role == "user" else "💬"):
                st.markdown(msg["content"])

    if USE_GROQ:
        st.caption("Powered by local retrieval and GROQ answer generation.")
    else:
        st.caption("Powered by local retrieval and local LLM answer generation.")


if __name__ == "__main__":
    main()
