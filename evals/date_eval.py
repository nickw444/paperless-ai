"""Focused document-date extraction experiments.

Each method returns an issue date (YYYY-MM-DD or null) per document; results go to
data/dates/<name>.jsonl and are scored against the reference dates (incl. acceptable ones).

Methods
  text       chat model, OCR text only, date-focused prompt
  vision     chat (vision) model, first page image(s) + OCR text, date-focused prompt
  nuextract  NuExtract-style template extraction (JSON template in the prompt)
  clairic    /v1/systemone with a typed date field (Clairic-style extraction models)

Usage:
  python -m evals.date_eval run text --model Qwen3.5-9B-MLX-4bit [--ids dev|all|heldout]
  python -m evals.date_eval score [names...]
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

from evals.common import DATA, OmlxClient, load_corpus, load_predictions, page_images
from evals.score import load_gold

DATES = DATA / "dates"
MAX_CHARS = 5000

DATE_RULES = """The document date is the date the document itself was issued, sent or created:
- letters/notices: the letter date; invoices/bills: the invoice/issue date (not the due date);
- statements: the statement/issue date (not the period start; the period end only if no issue
  date is printed); receipts: the transaction date; emails: the sent date;
- forms: the date signed/completed; certificates: the issue date;
- screenshots/photos: the capture date in the filename (e.g. "Screenshot 2025-01-31 ...",
  "IMG_20250131", "2025-01-31 18-58 ...") when nothing else is printed.
Never use due dates, dates of birth, expiry dates, promotion/offer dates, event dates, payment
due dates or period start dates. If no such date can be determined, answer null.
Assume day-first numeric dates (DD/MM/YYYY)."""


def _norm(value) -> str | None:
    m = re.search(r"\d{4}-\d{2}-\d{2}", str(value or ""))
    if not m:
        return None
    try:
        return date.fromisoformat(m.group()).isoformat()
    except ValueError:
        return None


def _strip(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return text.split("</think>")[-1].strip()


def ask_chat(client, model, doc, images: int, thinking: bool) -> tuple[str | None, str]:
    prompt = f"""{DATE_RULES}

<filename>{doc["original_file_name"]}</filename>
<document_text>
{(doc["content"] or "")[:MAX_CHARS]}
</document_text>

Answer with JSON: {{"evidence": "<the exact text the date comes from, or null>",
"document_date": "YYYY-MM-DD" or null}}"""
    content: list | str = prompt
    if images:
        content = [{"type": "text", "text": prompt}]
        for p in page_images(doc["id"])[:images]:
            url = f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"
            content.append({"type": "image_url", "image_url": {"url": url}})
    params = {
        "max_tokens": 300,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if thinking:
        params.update(
            max_tokens=4000,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            presence_penalty=1.0,
            thinking_budget=2000,
            chat_template_kwargs={"enable_thinking": True},
        )
    else:
        params["response_format"] = {"type": "json_object"}
    resp, _ = client.chat(model, [{"role": "user", "content": content}], **params)
    text = _strip(resp["choices"][0]["message"].get("content") or "")
    m = re.search(r"\{.*\}", text, flags=re.S)
    data = json.loads(m.group()) if m else {}
    return _norm(data.get("document_date")), str(data.get("evidence"))[:200]


def ask_nuextract(client, model, doc, images: int) -> tuple[str | None, str]:
    template = json.dumps(
        {"issue_date": "date-time", "due_date": "date-time", "issuer": "verbatim-string"}
    )
    prompt = (
        f"# Template:\n{template}\n# Context:\nFilename: {doc['original_file_name']}\n"
        f"{(doc['content'] or '')[:MAX_CHARS]}"
    )
    content: list | str = prompt
    if images:
        content = [{"type": "text", "text": prompt}]
        for p in page_images(doc["id"])[:images]:
            url = f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"
            content.append({"type": "image_url", "image_url": {"url": url}})
    resp, _ = client.chat(
        model, [{"role": "user", "content": content}], max_tokens=300, temperature=0
    )
    text = _strip(resp["choices"][0]["message"].get("content") or "")
    m = re.search(r"\{.*\}", text, flags=re.S)
    data = json.loads(m.group()) if m else {}
    return _norm(data.get("issue_date")), text[:200]


def ask_clairic(client, model, doc, images: int) -> tuple[str | None, str]:
    body = {
        "model": model,
        "state": f"Filename: {doc['original_file_name']}\n\n{(doc['content'] or '')[:MAX_CHARS]}",
        "questions": {
            "document_date": {"type": "date", "instructions": DATE_RULES},
        },
    }
    if images:
        body["images"] = [
            f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"
            for p in page_images(doc["id"])[:images]
        ]
    data, _ = client.post("/v1/systemone", body)
    answer = (data.get("answers") or {}).get("document_date") or {}
    return _norm(answer.get("value") or answer.get("date")), json.dumps(answer)[:200]


def run(args) -> None:
    corpus = load_corpus()
    client = OmlxClient()
    if args.ids in ("dev", "heldout", "all"):
        dev = json.loads((DATA / "dev.json").read_text())
        ids = {"dev": dev, "all": corpus.sample}.get(args.ids) or [
            i for i in corpus.sample if i not in set(dev)
        ]
    else:
        ids = [int(i) for i in args.ids.split(",")]
    name = args.name or f"{args.method}-{args.model}" + (
        f"-img{args.images}" if args.images else ""
    )
    name += "-think" if args.thinking else ""
    DATES.mkdir(parents=True, exist_ok=True)
    out = DATES / f"{name}.jsonl"
    done = {json.loads(line)["doc_id"] for line in out.open()} if out.exists() else set()
    todo = [i for i in ids if i not in done]
    print(f"{name}: {len(todo)} documents", flush=True)

    def one(doc_id):
        doc = corpus.docs[doc_id]
        start = time.monotonic()
        try:
            if args.method in ("text", "vision"):
                value, evidence = ask_chat(client, args.model, doc, args.images, args.thinking)
            elif args.method == "nuextract":
                value, evidence = ask_nuextract(client, args.model, doc, args.images)
            else:
                value, evidence = ask_clairic(client, args.model, doc, args.images)
            err = None
        except Exception as exc:  # noqa: BLE001
            value, evidence, err = None, "", f"{type(exc).__name__}: {exc}"[:300]
        return {
            "doc_id": doc_id,
            "date": value,
            "evidence": evidence,
            "error": err,
            "s": time.monotonic() - start,
        }

    with ThreadPoolExecutor(args.workers) as pool, out.open("a") as f:
        futures = [pool.submit(one, i) for i in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            f.write(json.dumps(row) + "\n")
            f.flush()
            status = row["error"] or row["date"]
            print(f"[{n}/{len(todo)}] {row['doc_id']} {row['s']:.1f}s {status}", flush=True)


def score(args) -> None:
    corpus = load_corpus()
    gold = load_gold(corpus)
    dev = set(json.loads((DATA / "dev.json").read_text()))
    rows = {}
    for path in sorted(DATES.glob("*.jsonl")):
        if args.names and path.stem not in args.names:
            continue
        rows[path.stem] = {r["doc_id"]: r for r in map(json.loads, path.open())}
    for system in ("codex-baseline", "agent-v1c", "agent-v2c-think"):
        preds = load_predictions(system)
        rows[system] = {
            i: {"date": p.get("document_date"), "error": p.get("error")} for i, p in preds.items()
        }
    common = set.intersection(*(set(r) for r in rows.values())) if args.common else None
    print("| method | n | all | held-out | errors |\n|---|---|---|---|---|")
    for name, preds in rows.items():
        ids = [i for i in preds if common is None or i in common]

        def acc(sub, preds=preds):
            if not sub:
                return float("nan")
            ok = 0
            for i in sub:
                g = gold[i]
                accept = {g.get("document_date")} | set(
                    (g.get("acceptable") or {}).get("document_date") or []
                )
                ok += preds[i]["date"] in accept
            return ok / len(sub)

        held = [i for i in ids if i not in dev]
        errors = sum(1 for i in ids if preds[i].get("error"))
        print(f"| {name} | {len(ids)} | {acc(ids):.0%} | {acc(held):.0%} | {errors} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("method", choices=["text", "vision", "nuextract", "clairic"])
    r.add_argument("--model", required=True)
    r.add_argument("--images", type=int, default=0)
    r.add_argument("--thinking", action="store_true")
    r.add_argument("--ids", default="all")
    r.add_argument("--name")
    r.add_argument("--workers", type=int, default=2)
    s = sub.add_parser("score")
    s.add_argument("names", nargs="*")
    s.add_argument("--common", action="store_true")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else score(args)


if __name__ == "__main__":
    main()
