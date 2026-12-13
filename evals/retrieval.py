"""Nearest-neighbour retrieval over the already-labelled Paperless corpus.

Each document is embedded from its original filename + OCR text (never its title or labels,
which are outputs). For a query document we return the most similar *other* documents together
with the labels they currently carry in Paperless, as hints for local conventions.

Usage (build the index): python -m evals.retrieval --build
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from evals.common import STAGES, Corpus, OmlxClient, load_corpus

EMBED_MODEL = "Qwen3-Embedding-0.6B-8bit"
EMBED_CHARS = 2000
INDEX_DIR = STAGES / "embeddings"


def embed_text(doc: dict) -> str:
    return f"{doc['original_file_name']}\n{(doc['content'] or '')[:EMBED_CHARS]}"


def build_index(client: OmlxClient, corpus: Corpus, batch: int = 16) -> None:
    ids = sorted(corpus.docs)
    vectors = []
    for start in range(0, len(ids), batch):
        chunk = ids[start : start + batch]
        resp, _ = client.post(
            "/v1/embeddings",
            {"model": EMBED_MODEL, "input": [embed_text(corpus.docs[i]) for i in chunk]},
        )
        vectors += [d["embedding"] for d in sorted(resp["data"], key=lambda d: d["index"])]
        print(f"\r{start + len(chunk)}/{len(ids)}", end="", flush=True)
    print()
    matrix = np.asarray(vectors, dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", matrix)
    (INDEX_DIR / "ids.json").write_text(json.dumps(ids))


class Neighbours:
    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.matrix = np.load(INDEX_DIR / "vectors.npy")
        self.ids = json.loads((INDEX_DIR / "ids.json").read_text())
        self.row = {doc_id: n for n, doc_id in enumerate(self.ids)}
        self.semantic_tags = {t.id for t in corpus.options.tags}

    def similar(self, doc_id: int, k: int = 8) -> list[tuple[int, float]]:
        sims = self.matrix @ self.matrix[self.row[doc_id]]
        order = np.argsort(-sims)
        return [(self.ids[j], float(sims[j])) for j in order if self.ids[j] != doc_id][:k]

    def labels(self, doc_id: int) -> dict:
        d = self.corpus.docs[doc_id]
        c = self.corpus
        return {
            "filename": d["original_file_name"],
            "excerpt": " ".join((d["content"] or "").split())[:240],
            "document_type": c.name("document_types", d["document_type"]),
            "tags": [c.name("tags", t) for t in d["tags"] if t in self.semantic_tags],
            "correspondent": c.name("correspondents", d["correspondent"]),
            "storage_path": c.name("storage_paths", d["storage_path"]),
        }

    def examples_block(self, doc_id: int, k: int = 8) -> str:
        rows = []
        for other, sim in self.similar(doc_id, k):
            rows.append({"similarity": round(sim, 3), **self.labels(other)})
        return json.dumps(rows, ensure_ascii=False, indent=1)


EXAMPLES_PREAMBLE = """These are past documents from the same archive that look similar to this one,
with the labels they were given. Those labels were assigned automatically and can be wrong. Use them
as hints about this archive's conventions (which correspondent name is used for a sender, whose
storage path a recurring account goes to, which tags recurring documents get), but decide from
the document itself and the rules."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--show", type=int)
    args = ap.parse_args()
    corpus = load_corpus()
    if args.build:
        build_index(OmlxClient(), corpus)
    if args.show:
        print(Neighbours(corpus).examples_block(args.show))


if __name__ == "__main__":
    main()
