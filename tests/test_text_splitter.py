"""Tests for core.text_splitter."""

from langchain_core.documents import Document

from core.text_splitter import get_text_splitter


def test_get_text_splitter_chunks_long_text():
    splitter = get_text_splitter()
    docs = [Document(page_content="word " * 300, metadata={"title": "T"})]
    chunks = splitter.split_documents(docs)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.page_content.strip()
