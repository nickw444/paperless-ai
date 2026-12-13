"""Tests for agent construction."""

from config.settings import Settings
from llm.codex import CodexAgent
from llm.factory import build_agent
from llm.omlx import OmlxAgent
from llm.omlx.retrieval import EmbeddingIndex


class UnusedPaperless:
    """The factory must not call Paperless eagerly; retrieval loads documents lazily."""

    def __getattr__(self, name):
        raise AssertionError(f"Paperless accessed during construction: {name}")


def _settings(**overrides) -> Settings:
    return Settings(paperless={"url": "http://paperless.example", "api_token": "t"}, **overrides)


def test_build_agent_returns_codex_by_default():
    assert isinstance(build_agent(_settings(), UnusedPaperless()), CodexAgent)


def test_build_agent_returns_omlx_agent_with_example_index():
    agent = build_agent(
        _settings(agent="omlx", omlx={"url": "http://omlx", "api_key": "k"}), UnusedPaperless()
    )

    assert isinstance(agent, OmlxAgent)
    assert isinstance(agent.example_provider, EmbeddingIndex)
    assert agent.client.session.headers["Authorization"] == "Bearer k"


def test_build_agent_skips_examples_without_embedding_model():
    agent = build_agent(_settings(agent="omlx", omlx={"embedding_model": None}), UnusedPaperless())
    assert agent.example_provider is None
