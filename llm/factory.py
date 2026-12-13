"""Construct the configured categorization agent."""

from __future__ import annotations

from pathlib import Path

from config.settings import Settings
from llm.codex import CodexAgent
from llm.schemas import DocumentCategorizer


def build_agent(settings: Settings, paperless, *, debug: bool = False) -> DocumentCategorizer:
    """Return a Codex or oMLX agent according to `settings.agent`."""
    if settings.agent == "codex":
        return CodexAgent(debug=debug)

    from llm.omlx import OmlxAgent, OmlxClient
    from llm.omlx.retrieval import EmbeddingIndex, paperless_document_loader

    config = settings.omlx
    client = OmlxClient(
        config.url, config.api_key, timeout=config.timeout, swap_models=config.swap_models
    )
    example_provider = None
    if config.embedding_model and config.examples:
        embedding_model = config.embedding_model
        example_provider = EmbeddingIndex(
            embed=lambda texts: client.embed(embedding_model, texts),
            load_documents=paperless_document_loader(
                paperless, tag_names=set(settings.metadata_guidance.tags)
            ),
            cache_path=Path(config.index_path),
        )
    return OmlxAgent(config, client, example_provider=example_provider)
