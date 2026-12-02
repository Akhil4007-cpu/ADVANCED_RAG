"""Tests for core.embeddings."""

import numpy as np
import pytest
import sentence_transformers
from unittest import mock

from core.embeddings import LocalEmbeddings, get_embeddings


def _fake_model(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    model = mock.MagicMock()
    model.encode.return_value = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32)
    return model


def test_embed_texts_returns_lists(monkeypatch):
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _fake_model)
    emb = LocalEmbeddings()
    out = emb.embed_texts(["a", "b"])
    expected = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    assert len(out) == len(expected)
    for row, exp_row in zip(out, expected):
        assert row == pytest.approx(exp_row)
    assert all(isinstance(row, list) for row in out)


def test_embed_texts_empty(monkeypatch):
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _fake_model)
    emb = LocalEmbeddings()
    assert emb.embed_texts([]) == []


def test_embed_query(monkeypatch):
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _fake_model)
    emb = LocalEmbeddings()
    out = emb.embed_query("hello")
    assert out == pytest.approx([0.1, 0.2, 0.3])


def test_get_embeddings_cached(monkeypatch):
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _fake_model)
    first = get_embeddings()
    second = get_embeddings()
    assert first is second
