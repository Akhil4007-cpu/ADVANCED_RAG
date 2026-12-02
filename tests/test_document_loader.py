"""Tests for core.document_loader."""

import os

import pytest
from langchain_core.documents import Document

from core.document_loader import load_documents


def _write_csv(tmpdir, content, name="data.csv"):
    path = os.path.join(tmpdir, name)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(content)
    return path


def test_load_csv_parses_rows(tmp_path):
    path = _write_csv(tmp_path, "title,main_speaker,text\nA,Speaker A,hello world\nB,Speaker B,foo bar\n")
    docs = load_documents(path)
    assert len(docs) == 2
    assert isinstance(docs[0], Document)
    assert docs[0].metadata["title"] == "A"
    assert docs[0].metadata["main_speaker"] == "Speaker A"
    assert "hello world" in docs[0].page_content


def test_load_csv_custom_columns(tmp_path):
    path = _write_csv(tmp_path, "name,value\nalpha,1\nbeta,2\n")
    docs = load_documents(path)
    assert len(docs) == 2
    assert docs[0].metadata["name"] == "alpha"
    assert docs[0].metadata["value"] == "1"


def test_load_unsupported_format_raises(tmp_path):
    path = os.path.join(tmp_path, "data.xyz")
    with open(path, "w", encoding="utf-8") as f:
        f.write("not supported")
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_documents(path)


def test_load_nonexistent_raises(tmp_path):
    path = os.path.join(tmp_path, "missing.csv")
    with pytest.raises(FileNotFoundError):
        load_documents(path)
