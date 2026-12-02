"""Tests for core.llm."""

import sys
from unittest import mock

from config.settings import USE_GROQ


def _make_local_llm(monkeypatch):
    torch = mock.MagicMock()
    torch.cuda.is_available.return_value = False
    torch.device.return_value = "cpu"
    transformers = mock.MagicMock()
    tokenizer = mock.MagicMock()
    tokenizer.model_max_length = 512

    class _BatchEncoding(dict):
        def to(self, device):
            return self

    tokenizer.return_value = _BatchEncoding({"input_ids": [[1, 2, 3]], "attention_mask": [[1, 1, 1]]})
    transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
    model = mock.MagicMock()
    model.to.return_value = model
    model.generate.return_value = [[4, 5, 6]]
    transformers.AutoModelForSeq2SeqLM.from_pretrained.return_value = model
    tokenizer.decode.return_value = "generated answer"

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    from core.llm import LocalLLM

    return LocalLLM()


def test_local_llm_generate(monkeypatch):
    llm = _make_local_llm(monkeypatch)
    out = llm.generate("What is X?", "Context about X.")
    assert out == "generated answer"
    llm.tokenizer.assert_called()
    llm.model.generate.assert_called_once()


def _make_groq_llm(monkeypatch):
    groq = mock.MagicMock()
    client = mock.MagicMock()
    completion = mock.MagicMock()
    message = mock.MagicMock()
    message.content = "groq answer"
    choice = mock.MagicMock()
    choice.message = message
    completion.choices = [choice]
    client.chat.completions.create.return_value = completion
    groq.Groq.return_value = client
    monkeypatch.setitem(sys.modules, "groq", groq)

    from core.llm import GroqLLM

    return GroqLLM()


def test_groq_llm_generate(monkeypatch):
    llm = _make_groq_llm(monkeypatch)
    out = llm.generate("What is X?", "Context about X.")
    assert out == "groq answer"
    llm.client.chat.completions.create.assert_called_once()


def test_settings_use_groq_flag():
    # USE_GROQ is derived from GROQ_API_KEY; just assert it is a bool.
    assert isinstance(USE_GROQ, bool)
