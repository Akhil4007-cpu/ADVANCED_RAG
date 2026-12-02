"""Tests for core.agent."""

from unittest import mock

import core.agent as agent_mod


class _FakeHit:
    def __init__(self, text, metadata=None):
        self.page_content = text
        self.metadata = metadata or {}


def test_query_returns_answer_and_sources(monkeypatch):
    hits = [
        (_FakeHit("text one", {"title": "One"}), 0.9),
        (_FakeHit("text two", {"title": "Two"}), 0.5),
    ]
    monkeypatch.setattr(agent_mod, "search_similar_chunks", lambda q, namespace, k: hits)

    fake_llm = mock.MagicMock()
    fake_llm.generate.return_value = "synthesized answer"

    agent = agent_mod.RAGAgent(namespace="ns", llm=fake_llm)
    answer, sources = agent.query("what is it?")

    assert answer == "synthesized answer"
    assert len(sources) == 2
    assert sources[0] == {"title": "One", "score": 0.9}
    assert sources[1] == {"title": "Two", "score": 0.5}
    fake_llm.generate.assert_called_once()
    assert "text one" in fake_llm.generate.call_args.args[1]


def test_query_empty_hits_returns_default(monkeypatch):
    monkeypatch.setattr(agent_mod, "search_similar_chunks", lambda q, namespace, k: [])
    fake_llm = mock.MagicMock()
    agent = agent_mod.RAGAgent(namespace="ns", llm=fake_llm)
    answer, sources = agent.query("nothing here")
    assert answer == "I couldn't find any matching TEDx content in the knowledge base."
    assert sources == []
    fake_llm.generate.assert_not_called()


def test_build_agent_returns_agent(monkeypatch):
    fake_llm = mock.MagicMock()
    monkeypatch.setattr("core.llm.get_llm", lambda: fake_llm)
    agent = agent_mod.build_agent(namespace="ns")
    assert isinstance(agent, agent_mod.RAGAgent)
    assert agent.namespace == "ns"
    assert agent.llm is fake_llm
