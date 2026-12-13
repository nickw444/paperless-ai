"""Blind pairwise judging of two systems where they disagree.

`packets` writes one JSON file per batch: for each document/field where the systems differ,
the document text, page image paths and the two answers as anonymous "A"/"B" (order
randomised). The key mapping A/B to systems is stored separately. A judge (e.g. a non-OpenAI
model) writes verdicts; `tally` reports wins per system.

Usage:
  python -m evals.blind_judge packets SYS1 SYS2 [--batches 4]
  python -m evals.blind_judge tally SYS1 SYS2
Verdict files: data/judge/<SYS1>__<SYS2>/batch-N.verdicts.jsonl with lines
  {"item": "<id>", "verdict": "A" | "B" | "both" | "neither", "reason": "..."}
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from evals.common import DATA, load_corpus, load_predictions, page_images
from evals.diff import describe

FIELDS = ["document_type", "tags", "correspondent", "storage_path", "document_date"]
MAX_CHARS = 6000


def judge_dir(a: str, b: str):
    return DATA / "judge" / f"{a}__{b}"


def make_packets(a: str, b: str, batches: int) -> None:
    corpus = load_corpus()
    pa, pb = load_predictions(a), load_predictions(b)
    rng = random.Random(7)
    items, key = [], {}
    for doc_id in sorted(set(pa) & set(pb)):
        if pa[doc_id].get("error") or pb[doc_id].get("error"):
            continue
        for field in FIELDS:
            va, vb = describe(corpus, pa[doc_id], field), describe(corpus, pb[doc_id], field)
            if va == vb:
                continue
            item_id = f"{doc_id}:{field}"
            flip = rng.random() < 0.5
            key[item_id] = {"A": b if flip else a, "B": a if flip else b}
            doc = corpus.docs[doc_id]
            items.append(
                {
                    "item": item_id,
                    "doc_id": doc_id,
                    "field": field,
                    "A": vb if flip else va,
                    "B": va if flip else vb,
                    "original_file_name": doc["original_file_name"],
                    "page_images": [str(p.resolve()) for p in page_images(doc_id)],
                    "ocr_text": (doc["content"] or "")[:MAX_CHARS],
                }
            )
    out = judge_dir(a, b)
    out.mkdir(parents=True, exist_ok=True)
    (out / "key.json").write_text(json.dumps(key, indent=1))
    by_doc: dict[int, list] = {}
    for item in items:
        by_doc.setdefault(item["doc_id"], []).append(item)
    docs = sorted(by_doc)
    for n in range(batches):
        chunk = [it for d in docs[n::batches] for it in by_doc[d]]
        (out / f"batch-{n + 1}.json").write_text(json.dumps(chunk, indent=1, ensure_ascii=False))
    print(f"{len(items)} disagreements over {len(docs)} documents -> {out}")


def tally(a: str, b: str) -> None:
    out = judge_dir(a, b)
    key = json.loads((out / "key.json").read_text())
    wins: Counter = Counter()
    per_field: dict[str, Counter] = {}
    for path in sorted(out.glob("batch-*.verdicts.jsonl")):
        for line in path.open():
            if not line.strip():
                continue
            v = json.loads(line)
            verdict = v["verdict"]
            winner = key[v["item"]].get(verdict, verdict)  # "both"/"neither" pass through
            wins[winner] += 1
            per_field.setdefault(v["item"].split(":")[1], Counter())[winner] += 1
    print(f"judged {sum(wins.values())} of {len(key)} disagreements: {dict(wins)}")
    for field, counter in per_field.items():
        print(f"  {field}: {dict(counter)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["packets", "tally"])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--batches", type=int, default=4)
    args = ap.parse_args()
    if args.mode == "packets":
        make_packets(args.a, args.b, args.batches)
    else:
        tally(args.a, args.b)


if __name__ == "__main__":
    main()
