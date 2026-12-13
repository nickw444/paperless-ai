"""Resolve disagreements between the gold labels and a second-opinion labeller.

A Codex model sees the document plus both candidate answers for each disputed field and
returns the final answer and any other acceptable answers. Writes gold/adjudicated.jsonl;
load_gold() applies it on top of the batch gold files.

Usage: python -m evals.adjudicate --second gpt-6.2-sol --model gpt-6.1-terra
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from evals.common import DATA, load_corpus, page_images
from evals.score import load_gold

FIELDS = ["document_type", "tags", "correspondent", "storage_path", "document_date"]
MAX_CHARS = 8000

INSTRUCTIONS = """Two careful labellers disagreed on some fields for a document in a personal
Paperless-ngx archive. Decide the correct answer for each disputed field by examining the
document (OCR text and attached page image) and applying the labelling rules in <options>
literally.

Field meanings: document_type / storage_path = one option name or null; tags = list of tag
names; correspondent = sender/issuer (exact name from the correspondents list, or
"NEW: <name>", or null if no identifiable sender); document_date = issue date YYYY-MM-DD or null.

For each disputed field return: field, final (JSON-encoded value, e.g. "\\"Receipt\\"", "null",
"[\\"Tax\\"]"), acceptable (JSON-encoded list of other values that are also defensible; "[]" if
none) and a short reason. Do not run any commands."""


def schema() -> dict:
    item = {
        "type": "object",
        "properties": {
            "field": {"type": "string"},
            "final": {"type": "string"},
            "acceptable": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["field", "final", "acceptable", "reason"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"decisions": {"type": "array", "items": item}},
        "required": ["decisions"],
        "additionalProperties": False,
    }


def disagreements(gold: dict, second: dict) -> list[str]:
    acc = gold.get("acceptable") or {}
    out = []
    for f in FIELDS:
        if f == "tags":
            opt = set(acc.get("tags_optional") or [])
            if set(second["tags"]) - opt != set(gold["tags"]) - opt:
                out.append(f)
        elif second[f] != gold.get(f) and second[f] not in (acc.get(f) or []):
            out.append(f)
    return out


def adjudicate(doc, gold, second, fields, options, correspondents, model, effort) -> dict:
    alternatives = gold.get("acceptable") or {}
    disputes = {}
    for f in fields:
        disputes[f] = {"labeller_a": gold.get(f), "labeller_b": second[f]}
        if alternatives.get(f):
            disputes[f]["labeller_a_alternatives"] = alternatives[f]
    notes = {"labeller_a_notes": gold.get("notes"), "labeller_b_notes": second.get("notes")}
    prompt = f"""{INSTRUCTIONS}

<options>
{options}
</options>

<correspondents>
{correspondents}
</correspondents>

<disputed_fields>
{json.dumps(disputes, indent=1)}
</disputed_fields>

<labeller_notes>
{json.dumps(notes, indent=1)}
</labeller_notes>

<original_file_name>{doc["original_file_name"]}</original_file_name>
<ocr_text>
{(doc["content"] or "")[:MAX_CHARS]}
</ocr_text>"""
    with tempfile.TemporaryDirectory() as tmp:
        schema_path = Path(tmp) / "schema.json"
        schema_path.write_text(json.dumps(schema()))
        out_path = Path(tmp) / "out.json"
        cmd = ["codex", "exec", "--model", model, "--skip-git-repo-check"]
        cmd += ["--config", f'model_reasoning_effort="{effort}"']
        for img in page_images(doc["id"])[:2]:
            cmd += ["--image", str(img)]
        cmd += ["--output-schema", str(schema_path), "-o", str(out_path), "-"]
        subprocess.run(
            cmd, input=prompt, capture_output=True, text=True, timeout=900, check=True, cwd=tmp
        )
        result = json.loads(out_path.read_text())
    decisions = {}
    for d in result["decisions"]:
        decisions[d["field"]] = {
            "final": json.loads(d["final"]),
            "acceptable": json.loads(d["acceptable"]),
            "reason": d["reason"],
        }
    return {"doc_id": doc["id"], "decisions": decisions}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--second", default="gpt-6.2-sol")
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    corpus = load_corpus()
    gold = load_gold(corpus, adjudicated=False)
    second_path = DATA / "gold" / f"second-{args.second}.jsonl"
    second = {json.loads(line)["doc_id"]: json.loads(line) for line in second_path.open()}
    options = (DATA / "gold" / "options.json").read_text()
    correspondents = (DATA / "gold" / "correspondents.txt").read_text()
    out = DATA / "gold" / "adjudicated.jsonl"
    done = {json.loads(line)["doc_id"] for line in out.open()} if out.exists() else set()
    todo = {i: disagreements(gold[i], s) for i, s in second.items() if i not in done}
    todo = {i: f for i, f in todo.items() if f}
    print(f"{len(todo)} documents with disagreements", flush=True)
    with ThreadPoolExecutor(args.workers) as pool, out.open("a") as f:
        futures = {
            pool.submit(
                adjudicate,
                corpus.docs[i],
                gold[i],
                second[i],
                fields,
                options,
                correspondents,
                args.model,
                args.effort,
            ): i
            for i, fields in todo.items()
        }
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                f.write(json.dumps(fut.result()) + "\n")
                f.flush()
                print(f"[{n}/{len(todo)}] {futures[fut]} ok", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[{n}/{len(todo)}] {futures[fut]} ERROR {exc}"[:300], flush=True)


if __name__ == "__main__":
    main()
