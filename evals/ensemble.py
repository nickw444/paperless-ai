"""Combine several runs into one prediction set.

Modes:
  vote    per-field majority across runs (tags voted individually); ties -> first run
  fields  take each field from a named run, e.g. --pick tags=clefrun,correspondent=qwenrun

Usage:
  python -m evals.ensemble vote RUN1 RUN2 RUN3 --name ens-vote
  python -m evals.ensemble fields RUN1 RUN2 --pick tags=RUN1,storage_path=RUN2 --name ens-fields
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from evals.common import RUNS, load_predictions

FIELDS = {
    "document_type": ["document_type_id"],
    "tags": ["tag_ids"],
    "correspondent": ["correspondent_id", "new_correspondent_name"],
    "storage_path": ["storage_path_id"],
    "document_date": ["document_date"],
    "title": ["title"],
}


def _value(pred: dict, field: str):
    return tuple(json.dumps(pred.get(k)) for k in FIELDS[field])


def vote(preds: list[dict]) -> dict:
    out = dict(preds[0])
    for field, keys in FIELDS.items():
        if field == "tags":
            counts = Counter(t for p in preds for t in p.get("tag_ids") or [])
            out["tag_ids"] = sorted(t for t, c in counts.items() if c * 2 > len(preds))
            continue
        counts = Counter(_value(p, field) for p in preds)
        best = max(counts.values())
        winner = next(_value(p, field) for p in preds if counts[_value(p, field)] == best)
        for k, v in zip(keys, winner, strict=True):
            out[k] = json.loads(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["vote", "fields"])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--pick", default="")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    runs = [load_predictions(r) for r in args.runs]
    picks = dict(item.split("=", 1) for item in args.pick.split(",") if item)
    by_name = dict(zip(args.runs, runs, strict=True))
    common = set.intersection(*(set(r) for r in runs))
    out_path = RUNS / f"{args.name}.jsonl"
    with out_path.open("w") as f:
        for doc_id in sorted(common):
            preds = [r[doc_id] for r in runs if not r[doc_id].get("error")]
            if not preds:
                continue
            if args.mode == "vote":
                merged = vote(preds)
            else:
                merged = dict(runs[0][doc_id])
                for field, run in picks.items():
                    src = by_name[run][doc_id]
                    for k in FIELDS[field]:
                        merged[k] = src.get(k)
            merged["system"] = args.name
            merged["latency_s"] = sum(r[doc_id].get("latency_s", 0) for r in runs)
            merged["error"] = None
            f.write(json.dumps(merged) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
