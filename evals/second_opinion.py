"""Independent labelling pass with a Codex (ChatGPT) model, blind to existing/gold labels.

Usage: python -m evals.second_opinion --model gpt-6.2-sol [--effort medium] [--workers 6]
Writes evals/data/gold/second-<model>.jsonl
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from evals.common import DATA, load_corpus, page_images

MAX_CHARS = 8000

INSTRUCTIONS = """You are labelling one document from a personal Paperless-ngx archive to build a
reference dataset. Accuracy matters. Apply the use_when/avoid_when rules in the options literally.

Decide:
- document_type: one name from options.document_types, or null if none fits.
- tags: tag names from options.tags that the document is primarily about (often none).
- correspondent: the sender/issuer (never the recipient). Use an exact name from the
  correspondents list when one fits (allow close variants). Otherwise "NEW: <normalized name>".
  null only if there is no identifiable sender (e.g. a personal photo).
- storage_path: one name from options.storage_paths, or null when none clearly fits.
- document_date: the issue date YYYY-MM-DD (not due/payment/scan dates), or null if not shown.
- confidence: high | medium | low, and a short note on anything ambiguous.

A page image of the document is attached; use it when the OCR text is missing or unclear.
Do not run any commands; answer from the material given."""


def schema() -> dict:
    s = {"type": ["string", "null"]}
    props = {
        "document_type": s,
        "tags": {"type": "array", "items": {"type": "string"}},
        "correspondent": s,
        "storage_path": s,
        "document_date": s,
        "confidence": {"type": "string"},
        "notes": {"type": "string"},
    }
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def label(doc: dict, options: str, correspondents: str, model: str, effort: str) -> dict:
    text = doc["content"] or ""
    prompt = f"""{INSTRUCTIONS}

<options>
{options}
</options>

<correspondents>
{correspondents}
</correspondents>

<original_file_name>{doc["original_file_name"]}</original_file_name>
<ocr_text>
{text[:MAX_CHARS]}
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
            cmd, input=prompt, capture_output=True, text=True, timeout=600, check=True, cwd=tmp
        )
        result = json.loads(out_path.read_text())
    result["doc_id"] = doc["id"]
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    corpus = load_corpus()
    options = (DATA / "gold" / "options.json").read_text()
    correspondents = (DATA / "gold" / "correspondents.txt").read_text()
    out = DATA / "gold" / f"second-{args.model}.jsonl"
    done = {json.loads(line)["doc_id"] for line in out.open()} if out.exists() else set()
    todo = [i for i in corpus.sample if i not in done]
    print(f"{len(todo)} documents", flush=True)
    with ThreadPoolExecutor(args.workers) as pool, out.open("a") as f:
        futures = {
            pool.submit(label, corpus.docs[i], options, correspondents, args.model, args.effort): i
            for i in todo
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
