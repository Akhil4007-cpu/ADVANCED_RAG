"""Tests for core.vector_store."""

import os
from unittest import mock

import numpy as np

import core.vector_store as vs
from langchain_core.documents import Document


class _FakeChunk:
    def __init__(self, text, metadata=None):
        self.page_content = text
        self.metadata = metadata or {}


def _fake_embedder(vector):
    embedder = mock.MagicMock()
    embedder.embed_query.return_value = list(vector)
    embedder.embed_texts.return_value = [list(vector)]
    return embedder


def test_search_similar_chunks_returns_none_when_no_index(monkeypatch):
    monkeypatch.setattr(vs, "get_vectorstore", lambda *a, **k: None)
    assert vs.search_similar_chunks("anything") == []


def test_search_similar_chunks_ranks_by_similarity(monkeypatch):
    # Query vector [1, 0, 0] should be most similar to chunk 0 ([1, 0, 0]).
    embeddings = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    chunks = [
        _FakeChunk("first", {"title": "First"}),
        _FakeChunk("second", {"title": "Second"}),
        _FakeChunk("third", {"title": "Third"}),
    ]
    monkeypatch.setattr(vs, "get_vectorstore", lambda *a, **k: (embeddings, chunks))
    monkeypatch.setattr(vs, "get_embeddings", lambda: _fake_embedder([1.0, 1.0, 0.0]))

    results = vs.search_similar_chunks("query", k=2)
    assert len(results) == 2
    titles = {r[0].metadata["title"] for r in results}
    assert titles == {"First", "Second"}


def test_search_similar_chunks_respects_k(monkeypatch):
    embeddings = np.eye(4, dtype=np.float32)
    chunks = [_FakeChunk(f"doc {i}", {"title": f"T{i}"}) for i in range(4)]
    monkeypatch.setattr(vs, "get_vectorstore", lambda *a, **k: (embeddings, chunks))
    monkeypatch.setattr(vs, "get_embeddings", lambda: _fake_embedder([1.0, 0.0, 0.0, 0.0]))

    results = vs.search_similar_chunks("query", k=1)
    assert len(results) == 1
    assert results[0][0].metadata["title"] == "T0"


def test_ingest_documents_saves_index(monkeypatch, tmp_path):
    docs = [Document(page_content="hello world", metadata={"title": "T"})]

    class _FakeSplitter:
        def split_documents(self, documents):
            return documents

    monkeypatch.setattr(vs, "get_text_splitter", lambda: _FakeSplitter())
    monkeypatch.setattr(vs, "get_embeddings", lambda: _fake_embedder([0.5, 0.5]))
    monkeypatch.setattr(
        vs, "_index_paths", lambda namespace: {
            "dir": os.path.join(tmp_path, "idx"),
            "embeddings": os.path.join(tmp_path, "idx", "embeddings.npz"),
            "chunks": os.path.join(tmp_path, "idx", "chunks.pkl"),
        }
    )
    os.makedirs(os.path.join(tmp_path, "idx"), exist_ok=True)

    count = vs.ingest_documents(docs, namespace="test")
    assert count == 1
    assert os.path.exists(os.path.join(tmp_path, "idx", "embeddings.npz"))
    assert os.path.exists(os.path.join(tmp_path, "idx", "chunks.pkl"))


def test_get_index_stats(tmp_path, monkeypatch):
    import pickle

    idx_dir = os.path.join(tmp_path, "idx")
    os.makedirs(idx_dir, exist_ok=True)
    chunks_path = os.path.join(idx_dir, "chunks.pkl")
    with open(chunks_path, "wb") as f:
        pickle.dump([1, 2, 3], f)

    monkeypatch.setattr(
        vs, "_index_paths", lambda namespace: {
            "dir": idx_dir,
            "embeddings": os.path.join(idx_dir, "embeddings.npz"),
            "chunks": chunks_path,
        }
    )

    stats = vs.get_index_stats(namespace="test")
    assert stats == {"total_vector_count": 3, "collection_name": "test"}
