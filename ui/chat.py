"""Chat Interface — Handles message display and agent interaction."""

import streamlit as st
import re


def render_chat(agent=None):
    """Render a lightweight chat-like history viewer without agent calls."""

    for msg in st.session_state.messages:
        role = msg["role"]
        with st.chat_message(role, avatar="🧑‍💻" if role == "user" else "💬"):
            st.markdown(msg["content"])

    # Provide a simple input that only updates the local chat history.
    if prompt := st.chat_input("Enter a message (no LLM in lightweight mode)..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.experimental_rerun()
