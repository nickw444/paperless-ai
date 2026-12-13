"""Similar-document retrieval over the already-labelled Paperless archive.

Documents are embedded from their original filename + OCR text (never their title or labels,
which are model outputs). Vectors are cached in a local JSON file keyed by document id and
Paperless `modified` timestamp, so only new or changed documents are re-embedded.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

EMBED_CHARS = 2000
EXCERPT_CHARS = 240


@dataclass
class LabelledDocument:
    """A document in the archive with the labels it currently carries."""

    id: int
    filename: str
    content: str
    modified: str
    document_type: str | None = None
    tags: list[str] = field(default_factory=list)
    correspondent: str | None = None
    storage_path: str | None = None


class ExampleProvider(Protocol):
    def examples(self, document_id: int | None, filename: str, content: str, k: int) -> list[dict]:
        """Return up to k similar labelled documents (excluding document_id)."""
        ...


def embed_text(filename: str, content: str) -> str:
    return f"{filename}\n{(content or '')[:EMBED_CHARS]}"


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class EmbeddingIndex:
    """Embedding cache + cosine-similarity search over labelled documents.

    Args:
        embed: function mapping a batch of texts to vectors (e.g. OmlxClient.embed bound to a
            model).
        load_documents: function returning every labelled document in the archive.
        cache_path: JSON file used to persist vectors between runs (None keeps them in memory).
    """

    def __init__(
        self,
        *,
        embed: Callable[[list[str]], list[list[float]]],
        load_documents: Callable[[], Iterable[LabelledDocument]],
        cache_path: Path | None = None,
        batch_size: int = 16,
    ):
        self._embed = embed
        self._load_documents = load_documents
        self._cache_path = cache_path
        self._batch_size = batch_size
        self._documents: dict[int, LabelledDocument] | None = None
        self._vectors: dict[int, list[float]] = {}

    def _read_cache(self) -> dict[str, Any]:
        if self._cache_path and self._cache_path.exists():
            return json.loads(self._cache_path.read_text(encoding="utf-8"))
        return {}

    def _write_cache(self, cache: dict[str, Any]) -> None:
        if not self._cache_path:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(self._cache_path)

    def refresh(self) -> None:
        """Load documents and embed any that are new or changed since the cache was written."""
        documents = {doc.id: doc for doc in self._load_documents()}
        cache = self._read_cache()
        stale = [
            doc
            for doc in documents.values()
            if cache.get(str(doc.id), {}).get("modified") != doc.modified
        ]
        for start in range(0, len(stale), self._batch_size):
            batch = stale[start : start + self._batch_size]
            vectors = self._embed([embed_text(d.filename, d.content) for d in batch])
            for doc, vector in zip(batch, vectors, strict=True):
                cache[str(doc.id)] = {"modified": doc.modified, "vector": _normalize(vector)}
            self._write_cache(cache)
        self._documents = documents
        self._vectors = {
            int(doc_id): entry["vector"]
            for doc_id, entry in cache.items()
            if int(doc_id) in documents
        }

    def similar(
        self, document_id: int | None, filename: str, content: str, k: int
    ) -> list[tuple[LabelledDocument, float]]:
        if self._documents is None:
            self.refresh()
        assert self._documents is not None
        query = self._vectors.get(document_id) if document_id is not None else None
        if query is None:
            query = _normalize(self._embed([embed_text(filename, content)])[0])
        scored = [
            (sum(a * b for a, b in zip(query, vector, strict=True)), doc_id)
            for doc_id, vector in self._vectors.items()
            if doc_id != document_id
        ]
        scored.sort(reverse=True)
        return [(self._documents[doc_id], score) for score, doc_id in scored[:k]]

    def examples(self, document_id: int | None, filename: str, content: str, k: int) -> list[dict]:
        rows = []
        for doc, score in self.similar(document_id, filename, content, k):
            rows.append(
                {
                    "similarity": round(score, 3),
                    "filename": doc.filename,
                    "excerpt": " ".join((doc.content or "").split())[:EXCERPT_CHARS],
                    "document_type": doc.document_type,
                    "tags": doc.tags,
                    "correspondent": doc.correspondent,
                    "storage_path": doc.storage_path,
                }
            )
        return rows


def paperless_document_loader(paperless, *, tag_names: set[str] | None = None):
    """Build a `load_documents` callable that reads every document from a PaperlessClient.

    Only tags whose lowercase name is in `tag_names` (the guided tags the agent manages) are
    reported as labels; None reports every tag.
    """

    def load() -> list[LabelledDocument]:
        tags = {t.id: t.name for t in paperless.list_tags()}
        types = {t.id: t.name for t in paperless.list_document_types()}
        correspondents = {c.id: c.name for c in paperless.list_correspondents()}
        paths = {p.id: p.name for p in paperless.list_storage_paths()}
        out = []
        for doc in paperless.list_documents():
            out.append(
                LabelledDocument(
                    id=doc.id,
                    filename=doc.original_file_name,
                    content=doc.content or "",
                    modified=doc.modified.isoformat(),
                    document_type=types.get(doc.document_type),
                    tags=[
                        tags[t]
                        for t in doc.tags
                        if t in tags and (tag_names is None or tags[t].lower() in tag_names)
                    ],
                    correspondent=correspondents.get(doc.correspondent),
                    storage_path=paths.get(doc.storage_path),
                )
            )
        return out

    return load
