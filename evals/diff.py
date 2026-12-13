"""Show per-document misses for a system against the reference labels."""

import argparse

from evals.common import load_corpus, load_predictions
from evals.score import load_gold, score_doc

FIELDS = ["document_type", "tags", "correspondent", "storage_path", "document_date"]


def describe(corpus, pred: dict, field: str):
    if field == "document_type":
        return corpus.name("document_types", pred.get("document_type_id"))
    if field == "storage_path":
        return corpus.name("storage_paths", pred.get("storage_path_id"))
    if field == "tags":
        return sorted(corpus.name("tags", t) for t in pred.get("tag_ids") or [])
    if field == "correspondent":
        if pred.get("correspondent_id") is not None:
            return corpus.name("correspondents", pred["correspondent_id"])
        return f"NEW: {pred.get('new_correspondent_name')}"
    return pred.get(field)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("--fields", default=",".join(FIELDS[:4]))
    args = ap.parse_args()
    corpus = load_corpus()
    gold = load_gold(corpus)
    preds = load_predictions(args.system)
    for i, p in sorted(preds.items()):
        if p.get("error"):
            print(f"{i}: ERROR {p['error'][:120]}")
            continue
        s = score_doc(corpus, p, gold[i])
        for f in args.fields.split(","):
            if not s[f]:
                print(
                    f"{i} {f}: pred={describe(corpus, p, f)!r} gold={gold[i].get(f)!r} "
                    f"| {corpus.docs[i]['original_file_name'][:40]}"
                )


if __name__ == "__main__":
    main()
