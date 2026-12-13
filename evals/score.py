"""Score prediction runs against reference labels.

Usage: python -m evals.score [system ...] [--reference gold|existing] [--subset all|vision|email]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from evals.common import DATA, RUNS, Corpus, load_corpus, load_predictions
from evals.run_local import needs_vision

FIELDS = ["document_type", "tags", "correspondent", "storage_path", "document_date"]


def _norm(name: str | None) -> str:
    name = (name or "").lower()
    name = re.sub(r"\b(pty|ltd|limited|inc|llc|co|the|australia)\b", "", name)
    return re.sub(r"[^a-z0-9]", "", name)


def _initials(name: str | None) -> str:
    """'International Business Machines' -> 'ibm' (uppercase tokens kept whole)."""
    parts = re.findall(r"[A-Za-z0-9]+", name or "")
    return "".join(p.lower() if p.isupper() else p[0].lower() for p in parts)


def name_of_pred(pred: dict) -> str:
    return pred.get("new_correspondent_name") or ""


def load_gold(corpus: Corpus, *, adjudicated: bool = True) -> dict[int, dict]:
    """Opus gold labels, with adjudicated disagreement rulings applied on top."""
    gold = {}
    for path in sorted((DATA / "gold").glob("batch-*.gold.jsonl")):
        for line in path.open():
            if line.strip():
                g = json.loads(line)
                gold[g["doc_id"]] = g
    adj_path = DATA / "gold" / "adjudicated.jsonl"
    if adjudicated and adj_path.exists():
        for line in adj_path.open():
            a = json.loads(line)
            g = gold[a["doc_id"]]
            acc = g.setdefault("acceptable", {})
            for field, d in a["decisions"].items():
                previous_tags = list(g.get("tags") or [])
                g[field] = d["final"]
                if field == "tags":
                    # Tags the labellers disagreed on are treated as optional either way.
                    alts = [t for alt in d["acceptable"] for t in (alt or [])]
                    extra = (set(alts) | set(previous_tags)) ^ set(d["final"] or [])
                    acc["tags_optional"] = sorted(set(acc.get("tags_optional") or []) | extra)
                else:
                    acc[field] = [x for x in d["acceptable"] if x != d["final"]]
    return gold


def existing_as_gold(corpus: Corpus) -> dict[int, dict]:
    semantic = {t.id for t in corpus.options.tags}
    out = {}
    for i in corpus.sample:
        d = corpus.docs[i]
        out[i] = {
            "doc_id": i,
            "document_type": corpus.name("document_types", d["document_type"]),
            "tags": [corpus.name("tags", t) for t in d["tags"] if t in semantic],
            "correspondent": corpus.name("correspondents", d["correspondent"]),
            "storage_path": corpus.name("storage_paths", d["storage_path"]),
            "document_date": d["created_date"],
            "acceptable": {},
        }
    return out


def score_doc(corpus: Corpus, pred: dict, gold: dict) -> dict[str, float]:
    acc = gold.get("acceptable") or {}
    res: dict[str, float] = {}

    def single(field: str, kind: str) -> float:
        name = corpus.name(kind, pred.get(f"{field}_id"))
        ok = {gold.get(field)} | set(acc.get(field) or [])
        return float(name in ok)

    res["document_type"] = single("document_type", "document_types")
    res["storage_path"] = single("storage_path", "storage_paths")

    # Correspondent: existing match by name; new names fuzzy-matched against "NEW: x" gold.
    gold_corr = [gold.get("correspondent")] + list(acc.get("correspondent") or [])
    if pred.get("correspondent_id") is not None:
        name = corpus.name("correspondents", pred["correspondent_id"])
        res["correspondent"] = float(name in gold_corr)
    else:
        new = _norm(pred.get("new_correspondent_name"))
        if not new:
            res["correspondent"] = float(None in gold_corr)
        else:
            news = [g for g in gold_corr if g and g.startswith("NEW:")]
            targets = [_norm(g.removeprefix("NEW:")) for g in news]
            raw = [g.removeprefix("NEW:").strip() for g in news]
            res["correspondent"] = float(
                any(t and (new in t or t in new) for t in targets)
                or any(
                    _initials(r) == new or _initials(name_of_pred(pred)) == _norm(r) for r in raw
                )
            )

    optional = set(acc.get("tags_optional") or [])
    p_tags = {corpus.name("tags", t) for t in pred.get("tag_ids") or []} - optional
    g_tags = set(gold.get("tags") or []) - optional
    res["tags"] = float(p_tags == g_tags)
    res["_tag_tp"] = len(p_tags & g_tags)
    res["_tag_fp"] = len(p_tags - g_tags)
    res["_tag_fn"] = len(g_tags - p_tags)

    ok_dates = {gold.get("document_date")} | set(acc.get("document_date") or [])
    res["document_date"] = float(pred.get("document_date") in ok_dates)
    res["all4"] = float(
        all(res[f] for f in ["document_type", "tags", "correspondent", "storage_path"])
    )
    return res


def summarize(corpus: Corpus, system: str, gold: dict, ids: list[int]) -> dict:
    preds = load_predictions(system)
    rows, latencies, errors = [], [], 0
    for i in ids:
        p = preds.get(i)
        if p is None:
            continue
        if p.get("error"):
            errors += 1
            p = {}  # failed docs score zero
        else:
            latencies.append(p["latency_s"])
        rows.append(score_doc(corpus, p, gold[i]))
    if not rows:
        return {}
    out = {"system": system, "n": len(rows), "errors": errors}
    for f in FIELDS + ["all4"]:
        out[f] = sum(r[f] for r in rows) / len(rows)
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("_tag_tp", "_tag_fp", "_tag_fn"))
    out["tag_p"] = tp / (tp + fp) if tp + fp else 0.0
    out["tag_r"] = tp / (tp + fn) if tp + fn else 0.0
    out["lat_p50"] = statistics.median(latencies) if latencies else 0.0
    out["lat_p90"] = statistics.quantiles(latencies, n=10)[-1] if len(latencies) > 2 else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="*")
    ap.add_argument("--reference", choices=["gold", "existing"], default="gold")
    ap.add_argument(
        "--subset", choices=["all", "vision", "email", "text", "dev", "heldout"], default="all"
    )
    ap.add_argument("--markdown", type=Path)
    ap.add_argument(
        "--common", action="store_true", help="only documents present in every listed run"
    )
    args = ap.parse_args()

    corpus = load_corpus()
    gold = load_gold(corpus) if args.reference == "gold" else existing_as_gold(corpus)
    ids = [i for i in corpus.sample if i in gold]
    if args.subset == "vision":
        ids = [i for i in ids if needs_vision(corpus.docs[i])]
    elif args.subset == "email":
        ids = [i for i in ids if corpus.docs[i]["mime_type"] == "message/rfc822"]
    elif args.subset == "dev":
        dev = set(json.loads((DATA / "dev.json").read_text()))
        ids = [i for i in ids if i in dev]
    elif args.subset == "heldout":
        dev = set(json.loads((DATA / "dev.json").read_text()))
        ids = [i for i in ids if i not in dev]
    elif args.subset == "text":
        ids = [i for i in ids if not needs_vision(corpus.docs[i])]
    systems = args.systems or sorted(p.stem for p in RUNS.glob("*.jsonl"))
    if args.common:
        for s in systems:
            present = load_predictions(s)
            ids = [i for i in ids if i in present]

    header = (
        "| system | n | err | type | tags | tag P/R | corr | path | date | all4 | p50 s | p90 s |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [f"reference={args.reference} subset={args.subset} docs={len(ids)}", "", header]
    for s in systems:
        r = summarize(corpus, s, gold, ids)
        if not r:
            continue
        lines.append(
            f"| {s} | {r['n']} | {r['errors']} | {r['document_type']:.0%} | {r['tags']:.0%} | "
            f"{r['tag_p']:.0%}/{r['tag_r']:.0%} | {r['correspondent']:.0%} | "
            f"{r['storage_path']:.0%} | {r['document_date']:.0%} | {r['all4']:.0%} | "
            f"{r['lat_p50']:.1f} | {r['lat_p90']:.1f} |"
        )
    text = "\n".join(lines)
    print(text)
    if args.markdown:
        args.markdown.write_text(text + "\n")


if __name__ == "__main__":
    main()
