"""Run the production OmlxAgent over the eval sample (end-to-end check of the real code path).

The agent sees what production would see: Paperless OCR, the original file as attachment, and
current metadata reduced to the original filename (existing labels hidden). Similar-document
examples come from the production EmbeddingIndex built over the downloaded corpus.

Usage: python -m evals.run_agent [--ids dev] [--system NAME] [--set key=value ...]
  e.g. --set thinking=true --set thinking_budget=3000 --set temperature=0.6
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from config.settings import OmlxSettings
from evals.common import (
    DATA,
    OMLX_KEY,
    OMLX_URL,
    STAGES,
    Prediction,
    append_prediction,
    blank_metadata,
    done_ids,
    load_corpus,
)
from evals.run_codex import attachment_for
from llm.omlx import OmlxAgent, OmlxClient
from llm.omlx.retrieval import EmbeddingIndex, LabelledDocument


def corpus_loader(corpus):
    semantic = {t.id for t in corpus.options.tags}

    def load():
        return [
            LabelledDocument(
                id=d["id"],
                filename=d["original_file_name"],
                content=d["content"] or "",
                modified=d["modified"],
                document_type=corpus.name("document_types", d["document_type"]),
                tags=[corpus.name("tags", t) for t in d["tags"] if t in semantic],
                correspondent=corpus.name("correspondents", d["correspondent"]),
                storage_path=corpus.name("storage_paths", d["storage_path"]),
            )
            for d in corpus.docs.values()
        ]

    return load


def parse_overrides(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, value = item.split("=", 1)
        out[key] = json.loads(value) if value[:1] in "0123456789-[{tfn" else value
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="dev")
    ap.add_argument("--system", default="agent")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--set", action="append", default=[], help="OmlxSettings override key=value")
    args = ap.parse_args()

    config = OmlxSettings(url=OMLX_URL, api_key=OMLX_KEY, **parse_overrides(args.set))
    client = OmlxClient(
        config.url, config.api_key, timeout=config.timeout, swap_models=config.swap_models
    )
    corpus = load_corpus()
    index = None
    if config.embedding_model and config.examples:
        embedding_model = config.embedding_model
        index = EmbeddingIndex(
            embed=lambda texts: client.embed(embedding_model, texts),
            load_documents=corpus_loader(corpus),
            cache_path=STAGES / "agent-index.json",
        )
        index.refresh()
    agent = OmlxAgent(config, client, example_provider=index)

    if args.ids == "dev":
        ids = json.loads((DATA / "dev.json").read_text())
    elif args.ids == "all":
        ids = corpus.sample
    else:
        ids = [int(i) for i in args.ids.split(",")]
    todo = [i for i in ids if i not in done_ids(args.system)]
    print(f"{args.system}: {len(todo)} documents; config={config.model_dump(exclude={'api_key'})}")

    def run(doc_id: int) -> Prediction:
        doc = corpus.docs[doc_id]
        start = time.monotonic()
        result = agent.categorize_document(
            doc["content"] or "",
            corpus.options,
            blank_metadata(doc),
            attachment=attachment_for(doc),
            document_id=doc_id,
        )
        pred = Prediction(doc_id=doc_id, system=args.system, latency_s=time.monotonic() - start)
        if result.output is None:
            pred.error = result.error
            return pred
        out = result.output
        pred.title = out.title
        pred.document_date = out.document_date.isoformat() if out.document_date else None
        pred.document_type_id = out.document_type_id
        pred.tag_ids = out.tag_ids
        pred.correspondent_id = out.correspondent_id
        pred.new_correspondent_name = out.new_correspondent_name
        pred.storage_path_id = out.storage_path_id
        pred.extra["usage"] = result.usage_metadata.model_dump(mode="json")
        return pred

    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, i) for i in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            pred = fut.result()
            append_prediction(args.system, pred)
            status = (pred.error or "ok")[:100]
            print(f"[{n}/{len(todo)}] doc {pred.doc_id} {pred.latency_s:.1f}s {status}", flush=True)


if __name__ == "__main__":
    main()
