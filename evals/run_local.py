"""Run local (oMLX) classification pipelines over the eval sample.

Pipelines
---------
chat      single stage: (content [+ page images]) -> chat model -> JSON labels
extract   two stage:    content -> extraction model -> facts; facts + content -> chat model labels
decision  two stage:    facts (title/date/issuer) from extraction model; categorical fields from a
                        decision model (/v1/decisions) using option probabilities

Content sources
---------------
ocr       Paperless OCR text only
enhanced  Paperless OCR, replaced by vision-model OCR/description (stage `enhance`) when the
          Paperless text is missing/too short or the document is an image

Examples:
  python -m evals.run_local chat --model Qwen3.5-9B-MLX-4bit --content enhanced
  python -m evals.run_local extract --extractor Qwen3.5-4B-MLX-4bit --model Qwen3.5-9B-MLX-4bit
  python -m evals.run_local decision --extractor Qwen3.5-4B-MLX-4bit --model clef-flash-4bit
"""

from __future__ import annotations

import argparse
import base64
import difflib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

from pydantic import ValidationError

from evals.common import (
    DATA,
    STAGES,
    Corpus,
    OmlxClient,
    Prediction,
    append_prediction,
    blank_metadata,
    done_ids,
    load_corpus,
    page_images,
)
from evals.local_prompts import (
    build_classify_prompt,
    build_extract_prompt,
    build_names_prompt,
    classify_json_schema,
    extract_json_schema,
    facts_block,
    names_json_schema,
)
from evals.retrieval import EXAMPLES_PREAMBLE
from llm.schemas import CategorizationAgentOutput, validate_agent_output

MIN_OCR_CHARS = 100
NONE_OPTION = "none of these"


# ---------------------------------------------------------------- helpers


def _image_part(path) -> dict:
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n\n[Content truncated at {max_chars} characters]"


def needs_vision(doc: dict) -> bool:
    return doc["mime_type"].startswith("image/") or len((doc["content"] or "").strip()) < (
        MIN_OCR_CHARS
    )


def _json_from_text(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    if not text.startswith("{") and "{" in text:
        text = text[text.index("{") : text.rindex("}") + 1]
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    return json.loads(text)


def chat_json(
    client: OmlxClient,
    model: str,
    content: list | str,
    schema: dict,
    *,
    max_tokens: int = 1500,
    thinking: bool = False,
    sampling: dict | None = None,
) -> tuple[dict, float, dict]:
    body = {
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": thinking},
        **(sampling or {}),
    }
    if thinking:
        # A response_format grammar applies from the first token and suppresses reasoning,
        # so in thinking mode describe the schema in the prompt and parse the final answer.
        suffix = (
            "\n\nThink it through, then answer with ONLY a JSON object matching this JSON "
            f"Schema:\n{json.dumps(schema)}"
        )
        if isinstance(content, str):
            content = content + suffix
        else:
            content = [{"type": "text", "text": content[0]["text"] + suffix}, *content[1:]]
    else:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "output", "schema": schema, "strict": True},
        }
    resp, elapsed = client.chat(model, [{"role": "user", "content": content}], **body)
    text = resp["choices"][0]["message"].get("content") or ""
    return _json_from_text(text), elapsed, resp.get("usage", {})


def sampling_from_args(args) -> dict:
    out = {}
    for key in ("temperature", "top_p", "top_k", "presence_penalty", "thinking_budget"):
        value = getattr(args, key, None)
        if value is not None:
            out[key] = value
    return out


def vote(outputs: list[CategorizationAgentOutput]) -> CategorizationAgentOutput:
    """Majority vote per field across samples (tags voted individually)."""
    from collections import Counter

    def majority(values):
        return Counter(values).most_common(1)[0][0]

    n = len(outputs)
    tag_counts = Counter(t for o in outputs for t in o.tag_ids)
    corr = majority([(o.correspondent_id, o.new_correspondent_name) for o in outputs])
    return CategorizationAgentOutput(
        title=outputs[0].title,
        document_date=majority([o.document_date for o in outputs]),
        document_type_id=majority([o.document_type_id for o in outputs]),
        tag_ids=sorted(t for t, c in tag_counts.items() if c * 2 > n),
        correspondent_id=corr[0],
        new_correspondent_name=corr[1],
        storage_path_id=majority([o.storage_path_id for o in outputs]),
    )


# ---------------------------------------------------------------- content stage

ENHANCE_OCR_MODEL = "GLM-OCR-8bit"
ENHANCE_DESCRIBE_MODEL = "Qwen3.5-9B-MLX-4bit"
DESCRIBE_PROMPT = """This image was uploaded to a personal document archive. If it shows a document
(letter, receipt, bill, form, screen capture), transcribe all readable text in reading order.
If it is a photograph of a scene, object, person, pet or place, write a factual description of
what is visible (subjects, setting, notable objects) and include any readable text.
Start your answer with "DOCUMENT:" or "PHOTO:"."""


def enhanced_content(client: OmlxClient, doc: dict, *, describe_model: str) -> str:
    """Paperless OCR, or a vision-model transcription/description when OCR is missing."""
    ocr = doc["content"] or ""
    if not needs_vision(doc):
        return ocr
    cache = STAGES / f"enhance-{describe_model}" / f"{doc['id']}.txt"
    if cache.exists():
        return cache.read_text()
    parts: list = [{"type": "text", "text": DESCRIBE_PROMPT}]
    parts += [_image_part(p) for p in page_images(doc["id"])[:2]]
    resp, _ = client.chat(
        describe_model,
        [{"role": "user", "content": parts}],
        max_tokens=1500,
        temperature=0,
        chat_template_kwargs={"enable_thinking": False},
    )
    text = resp["choices"][0]["message"].get("content") or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if ocr.strip():
        text = f"{text}\n\n[Paperless OCR]\n{ocr}"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(text)
    return text


def get_content(client: OmlxClient, doc: dict, args) -> str:
    if args.content == "enhanced":
        return enhanced_content(client, doc, describe_model=args.describe_model)
    return doc["content"] or ""


# ---------------------------------------------------------------- extraction stage


def extract_facts(client: OmlxClient, doc: dict, content: str, args) -> tuple[dict, float]:
    key = f"extract-{args.extractor}-{args.content}-{args.max_chars}"
    cache = STAGES / key / f"{doc['id']}.json"
    if cache.exists():
        cached = json.loads(cache.read_text())
        return cached["facts"], cached["elapsed"]
    prompt = build_extract_prompt(
        filename=doc["original_file_name"], content=_truncate(content, args.max_chars)
    )
    facts, elapsed, _ = chat_json(client, args.extractor, prompt, extract_json_schema())
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"facts": facts, "elapsed": elapsed}))
    return facts, elapsed


# ---------------------------------------------------------------- pipelines


def _to_prediction(pred: Prediction, out: CategorizationAgentOutput) -> None:
    pred.title = out.title
    pred.document_date = out.document_date.isoformat() if out.document_date else None
    pred.document_type_id = out.document_type_id
    pred.tag_ids = out.tag_ids
    pred.correspondent_id = out.correspondent_id
    pred.new_correspondent_name = out.new_correspondent_name
    pred.storage_path_id = out.storage_path_id


def _coerce_date(value) -> str | None:
    """Keep a valid YYYY-MM-DD date; anything else becomes null (counted as a miss)."""
    if not value:
        return None
    m = re.search(r"\d{4}-\d{2}-\d{2}", str(value))
    if not m:
        return None
    try:
        return date.fromisoformat(m.group()).isoformat()
    except ValueError:
        return None


def _validated(payload: dict, corpus: Corpus) -> CategorizationAgentOutput:
    payload = dict(payload)
    # Small models sometimes set both; prefer the existing id.
    if payload.get("correspondent_id") is not None:
        payload["new_correspondent_name"] = None
    if payload.get("new_correspondent_name"):
        lower = payload["new_correspondent_name"].strip().lower()
        for c in corpus.options.correspondents:
            if c.name.lower() == lower:
                payload["correspondent_id"], payload["new_correspondent_name"] = c.id, None
    payload["tag_ids"] = sorted(set(payload.get("tag_ids") or []))
    payload["document_date"] = _coerce_date(payload.get("document_date"))
    return validate_agent_output(CategorizationAgentOutput.model_validate(payload), corpus.options)


def match_correspondent(name: str | None, corpus: Corpus) -> int | None:
    """Map a correspondent name to an existing id (exact, then normalized containment)."""
    if not name:
        return None
    lower = name.strip().lower()
    for c in corpus.options.correspondents:
        if c.name.lower() == lower:
            return c.id
    target = _norm_name(name)
    if len(target) < 3:
        return None
    best = None
    for c in corpus.options.correspondents:
        cand = _norm_name(c.name)
        if len(cand) >= 3 and (cand == target or cand in target or target in cand):
            if best is None or len(cand) > len(_norm_name(best.name)):
                best = c
    return best.id if best else None


def _norm_name(name: str) -> str:
    name = re.sub(r"\b(pty|ltd|limited|inc|llc|the|australia|group)\b", "", name.lower())
    return re.sub(r"[^a-z0-9]", "", name)


def names_to_ids(payload: dict, corpus: Corpus) -> dict:
    o = corpus.options
    types = {x.name: x.id for x in o.document_types}
    tags = {x.name: x.id for x in o.tags}
    paths = {x.name: x.id for x in o.storage_paths}
    corr_name = payload.get("correspondent")
    corr_id = match_correspondent(corr_name, corpus)
    return {
        "title": payload.get("title") or "",
        "document_date": payload.get("document_date"),
        "document_type_id": types.get(payload.get("document_type")),
        "tag_ids": [tags[t] for t in payload.get("tags") or [] if t in tags],
        "correspondent_id": corr_id,
        "new_correspondent_name": None if corr_id or not corr_name else corr_name.strip(),
        "storage_path_id": paths.get(payload.get("storage_path")),
    }


def run_chat(client, corpus, doc, pred, args, facts=None) -> None:
    content = get_content(client, doc, args)
    text = _truncate(content, args.max_chars)
    if facts is not None:
        text = f"<extracted_facts>\n{facts_block(facts)}\n</extracted_facts>\n\n{text}"
    if args.examples:
        text = (
            f"<similar_labelled_documents>\n{EXAMPLES_PREAMBLE}\n"
            f"{neighbours(corpus).examples_block(doc['id'], args.examples)}\n"
            f"</similar_labelled_documents>\n\n{text}"
        )
    label = "document" if facts is not None or args.examples else "ocr_content"
    if args.labels == "names":
        prompt = build_names_prompt(
            content=text,
            available_options=corpus.options,
            filename=doc["original_file_name"],
            content_label=label,
        )
        schema = names_json_schema(corpus.options)
    else:
        prompt = build_classify_prompt(
            content=text,
            available_options=corpus.options,
            current_metadata=blank_metadata(doc),
            content_label=label,
        )
        schema = classify_json_schema()
    parts: list | str = prompt
    if args.vision == "always" or (args.vision == "auto" and needs_vision(doc)):
        parts = [{"type": "text", "text": prompt}]
        parts += [_image_part(p) for p in page_images(doc["id"])[:1]]
    sampling = sampling_from_args(args)
    max_tokens = 1500 + (args.thinking_budget or (6000 if args.thinking else 0))
    outputs: list[CategorizationAgentOutput] = []
    last_error = None
    attempts = 0
    while len(outputs) < args.samples and attempts < args.samples + 2:
        attempts += 1
        try:
            payload, elapsed, usage = chat_json(
                client,
                args.model,
                parts,
                schema,
                thinking=args.thinking,
                sampling=sampling,
                max_tokens=max_tokens,
            )
            pred.latency_s += elapsed
            pred.extra.setdefault("usage", []).append(usage)
            if args.labels == "names":
                payload = names_to_ids(payload, corpus)
            outputs.append(_validated(payload, corpus))
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            last_error = f"invalid output: {exc}"[:300]
    if not outputs:
        pred.error = last_error
        return
    _to_prediction(pred, vote(outputs) if len(outputs) > 1 else outputs[0])
    pred.extra["samples"] = len(outputs)


_NEIGHBOURS = None


def neighbours(corpus: Corpus):
    global _NEIGHBOURS
    if _NEIGHBOURS is None:
        from evals.retrieval import Neighbours

        _NEIGHBOURS = Neighbours(corpus)
    return _NEIGHBOURS


def _choice_question(name: str, instructions: str, options, *, none_desc: str) -> dict:
    choices = [
        {"value": o.name, **({"description": _desc(o)} if _desc(o) else {})} for o in options
    ]
    choices.append({"value": NONE_OPTION, "description": none_desc})
    return {"type": "choice", "name": name, "instructions": instructions, "choices": choices}


def _desc(option) -> str | None:
    use = getattr(option, "use_when", None)
    avoid = getattr(option, "avoid_when", None)
    parts = []
    if use:
        parts.append(f"Use when: {use}")
    if avoid:
        parts.append(f"Avoid when: {avoid}")
    return " ".join(parts) or None


def shortlist_correspondents(corpus: Corpus, issuer: str | None, content: str, k: int):
    """Rank existing correspondents by similarity to the extracted issuer and document text."""
    issuer_n = _norm_name(issuer or "")
    text_n = _norm_name(content[:4000])
    scored = []
    for c in corpus.options.correspondents:
        cand = _norm_name(c.name)
        if len(cand) < 3:
            continue
        score = difflib.SequenceMatcher(None, issuer_n, cand).ratio() if issuer_n else 0.0
        if issuer_n and (cand in issuer_n or issuer_n in cand):
            score += 1.0
        if len(cand) >= 4 and cand in text_n:
            score += 0.75
        scored.append((score, c))
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:k]]


def decision_questions(corpus: Corpus, correspondents=None) -> list[dict]:
    o = corpus.options
    qs = [
        _choice_question(
            "document_type",
            "Which document type best describes this document?",
            o.document_types,
            none_desc="No listed document type fits.",
        ),
        _choice_question(
            "storage_path",
            "Whose document is this / where should it be filed?",
            o.storage_paths,
            none_desc="It does not clearly belong to any listed owner.",
        ),
        _choice_question(
            "correspondent",
            "Which organisation or person sent/issued this document?",
            correspondents if correspondents is not None else o.correspondents,
            none_desc="The sender is not in the list.",
        ),
    ]
    for tag in o.tags:
        qs.append(
            {
                "type": "predicate",
                "name": f"tag:{tag.id}",
                "instructions": f"Should this document be tagged '{tag.name}'? {_desc(tag) or ''}",
            }
        )
    return qs


def run_decision(client, corpus, doc, pred, args) -> None:
    content = get_content(client, doc, args)
    facts, extract_elapsed = extract_facts(client, doc, content, args)
    pred.latency_s += extract_elapsed
    state = (
        f"Filename: {doc['original_file_name']}\n\nExtracted facts:\n{facts_block(facts)}\n\n"
        f"Document text:\n{_truncate(content, args.max_chars)}"
    )
    if args.examples:
        state += (
            f"\n\nSimilar labelled documents (hints, may contain mistakes):\n"
            f"{neighbours(corpus).examples_block(doc['id'], args.examples)}"
        )
    if args.corr_mode == "match":
        questions = [q for q in decision_questions(corpus, []) if q["name"] != "correspondent"]
    else:
        shortlist = shortlist_correspondents(corpus, facts.get("issuer"), content, args.corr_k)
        if args.examples:
            seen = {c.id for c in shortlist}
            for other, _ in neighbours(corpus).similar(doc["id"], args.examples):
                cid = corpus.docs[other]["correspondent"]
                if cid is not None and cid not in seen:
                    seen.add(cid)
                    shortlist += [c for c in corpus.options.correspondents if c.id == cid]
        questions = decision_questions(corpus, shortlist)
    resp, elapsed = client.decisions(args.model, state, questions)
    pred.latency_s += elapsed
    answers = {a["name"]: a for a in resp["answers"]}
    by_name = {
        "document_type": {x.name: x.id for x in corpus.options.document_types},
        "storage_path": {x.name: x.id for x in corpus.options.storage_paths},
        "correspondent": {x.name: x.id for x in corpus.options.correspondents},
    }
    picked = {k: by_name[k].get(answers[k]["choice"]) for k in by_name if k in answers}
    pred.document_type_id = picked["document_type"]
    pred.storage_path_id = picked["storage_path"]
    if args.corr_mode == "match":
        pred.correspondent_id = match_correspondent(facts.get("issuer"), corpus)
    else:
        pred.correspondent_id = picked["correspondent"]
    if pred.correspondent_id is None and facts.get("issuer"):
        pred.new_correspondent_name = facts["issuer"]
    pred.tag_ids = sorted(
        int(name.split(":")[1])
        for name, a in answers.items()
        if name.startswith("tag:") and a["probability"] >= args.tag_threshold
    )
    pred.title = facts.get("title") or doc["original_file_name"]
    pred.document_date = _coerce_date(facts.get("document_date"))
    pred.extra["decision"] = {
        k: {"choice": a.get("choice"), "confidence": a.get("confidence"), "p": a.get("probability")}
        for k, a in answers.items()
    }


def run_one(client, corpus, doc_id, args) -> Prediction:
    doc = corpus.docs[doc_id]
    pred = Prediction(doc_id=doc_id, system=args.system)
    start = time.monotonic()
    try:
        if args.pipeline == "chat":
            run_chat(client, corpus, doc, pred, args)
        elif args.pipeline == "extract":
            content = get_content(client, doc, args)
            facts, extract_elapsed = extract_facts(client, doc, content, args)
            pred.latency_s += extract_elapsed
            run_chat(client, corpus, doc, pred, args, facts=facts)
        elif args.pipeline == "decision":
            run_decision(client, corpus, doc, pred, args)
    except Exception as exc:  # noqa: BLE001 - record and move on
        pred.error = f"{type(exc).__name__}: {exc}"[:500]
    pred.extra["wall_s"] = time.monotonic() - start
    return pred


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("pipeline", choices=["chat", "extract", "decision"])
    p.add_argument("--model", required=True)
    p.add_argument("--extractor", default="Qwen3.5-4B-MLX-4bit")
    p.add_argument("--content", choices=["ocr", "enhanced"], default="enhanced")
    p.add_argument("--describe-model", default=ENHANCE_DESCRIBE_MODEL)
    p.add_argument("--vision", choices=["never", "auto", "always"], default="never")
    p.add_argument("--max-chars", type=int, default=5000)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--labels", choices=["ids", "names"], default="names")
    p.add_argument("--corr-mode", choices=["shortlist", "match"], default="shortlist")
    p.add_argument("--corr-k", type=int, default=15)
    p.add_argument("--examples", type=int, default=0, help="k similar labelled docs as hints")
    p.add_argument("--samples", type=int, default=1, help="self-consistency votes")
    p.add_argument("--temperature", type=float)
    p.add_argument("--top-p", type=float)
    p.add_argument("--top-k", type=int)
    p.add_argument("--presence-penalty", type=float)
    p.add_argument("--thinking-budget", type=int)
    p.add_argument("--tag-threshold", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int)
    p.add_argument("--ids", help="comma separated doc ids")
    p.add_argument("--system", help="run name (default derived from options)")
    args = p.parse_args()
    if not args.system:
        parts = [args.pipeline, args.model, args.content, str(args.max_chars)]
        if args.pipeline != "chat":
            parts.insert(1, f"x{args.extractor}")
        if args.vision != "never":
            parts.append(f"vision-{args.vision}")
        if args.thinking:
            parts.append("think")
        if args.labels == "ids" and args.pipeline != "decision":
            parts.append("ids")
        if args.pipeline == "decision":
            parts.append(f"corr-{args.corr_mode}")
        if args.examples:
            parts.append(f"ex{args.examples}")
        if args.samples > 1:
            parts.append(f"vote{args.samples}")
        if args.temperature is not None:
            parts.append(f"t{args.temperature}")
        if args.thinking_budget:
            parts.append(f"tb{args.thinking_budget}")
        args.system = "_".join(parts)

    corpus = load_corpus()
    client = OmlxClient()
    if args.ids == "dev":
        ids = json.loads((DATA / "dev.json").read_text())
    elif args.ids:
        ids = [int(i) for i in args.ids.split(",")]
    else:
        ids = corpus.sample
    todo = [i for i in ids if i not in done_ids(args.system)][: args.limit]
    print(f"{args.system}: {len(todo)} documents", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_one, client, corpus, i, args) for i in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            pred = fut.result()
            append_prediction(args.system, pred)
            status = pred.error[:100] if pred.error else "ok"
            print(f"[{n}/{len(todo)}] doc {pred.doc_id} {pred.latency_s:.1f}s {status}", flush=True)


if __name__ == "__main__":
    main()
