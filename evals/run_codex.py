"""Baseline: run the production Codex agent over the eval sample.

Usage: uv run --group eval python -m evals.run_codex [--workers 4] [--system codex-baseline]
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from evals.common import (
    Prediction,
    append_prediction,
    blank_metadata,
    doc_dir,
    done_ids,
    load_corpus,
    original_file,
)
from llm.codex import CodexAgent
from paperless.models import DocumentAttachment

SUPPORTED = {"application/pdf", "image/jpeg", "image/png"}


def attachment_for(doc: dict) -> DocumentAttachment | None:
    """Mirror PaperlessClient.download_document_attachment: original if supported, else archive."""
    # Use the document's original filename, not the local copy's name. (Paperless names archived
    # files from their existing labels, which would leak the answers, so emails use the .eml name.)
    if doc["mime_type"] in SUPPORTED:
        path = original_file(doc["id"])
        mime = doc["mime_type"]
        filename = doc["original_file_name"]
    else:
        path = doc_dir(doc["id"]) / "archive.pdf"
        mime = "application/pdf"
        filename = doc["original_file_name"]
        if not path.exists():
            return None
    return DocumentAttachment(
        path=str(path.resolve()),
        source="original" if doc["mime_type"] in SUPPORTED else "archived",
        mime_type=mime,
        filename=filename,
        byte_size=path.stat().st_size,
    )


def run_one(agent: CodexAgent, corpus, doc_id: int, system: str) -> Prediction:
    doc = corpus.docs[doc_id]
    start = time.monotonic()
    result = agent.categorize_document(
        ocr_content=doc["content"] or "",
        available_options=corpus.options,
        current_metadata=blank_metadata(doc),
        attachment=attachment_for(doc),
    )
    pred = Prediction(doc_id=doc_id, system=system, latency_s=time.monotonic() - start)
    if result.output is None:
        pred.error = result.error or "no output"
        return pred
    out = result.output
    pred.title = out.title
    pred.document_date = out.document_date.isoformat() if out.document_date else None
    pred.document_type_id = out.document_type_id
    pred.tag_ids = out.tag_ids
    pred.correspondent_id = out.correspondent_id
    pred.new_correspondent_name = out.new_correspondent_name
    pred.storage_path_id = out.storage_path_id
    if result.usage_metadata:
        pred.extra["usage"] = result.usage_metadata.model_dump(mode="json")
    return pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--system", default="codex-baseline")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    corpus = load_corpus()
    agent = CodexAgent()
    todo = [i for i in corpus.sample if i not in done_ids(args.system)][: args.limit]
    print(f"{len(todo)} documents to run")
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run_one, agent, corpus, i, args.system): i for i in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            pred = fut.result()
            append_prediction(args.system, pred)
            status = pred.error[:80] if pred.error else "ok"
            print(f"[{n}/{len(todo)}] doc {pred.doc_id} {pred.latency_s:.1f}s {status}", flush=True)


if __name__ == "__main__":
    main()
