"""Staged evaluation runner: one pipeline stage across all documents at a time, with caching.

Runs the production OmlxAgent stages (content, examples, extract, classify, date, decide) in
order, each across every document before the next, so only one stage's model needs to be loaded
at a time. Each stage's output is cached under a key made from its model and settings, the
keys of the stages it depends on, and a hash of the prompt code. An experiment that changes
one stage only recomputes that stage and anything downstream of it.

Usage:
  python -m evals.run_staged --ids dev --system NAME [--set key=value ...] [--workers 2]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import llm.omlx.prompts as prompts_module
from config.settings import OmlxSettings
from evals.common import (
    DATA,
    OMLX_KEY,
    OMLX_URL,
    RUNS,
    STAGES,
    OmlxClient,
    Prediction,
    append_prediction,
    blank_metadata,
    load_corpus,
)
from evals.run_agent import corpus_loader, parse_overrides
from evals.run_codex import attachment_for
from llm.omlx import OmlxAgent
from llm.omlx import OmlxClient as AgentClient
from llm.omlx.agent import STAGES as PIPELINE
from llm.omlx.retrieval import EmbeddingIndex

CACHE = STAGES / "staged"
PROMPTS_HASH = hashlib.sha256(Path(prompts_module.__file__).read_bytes()).hexdigest()[:12]
# Bump when the inputs the harness feeds the agent change (invalidates every cached stage).
# 2: attachments carry the real Paperless filename instead of the local copy's name.
INPUT_VERSION = 2

# Config fields that affect each stage's output (besides its model and upstream stages).
STAGE_FIELDS = {
    "content": ["vision_model", "min_ocr_chars", "max_content_chars"],
    "examples": ["embedding_model", "examples"],
    "extract": ["extract_model"],
    "classify": [
        "chat_model",
        "thinking",
        "thinking_budget",
        "temperature",
        "top_p",
        "top_k",
        "presence_penalty",
    ],
    "date": ["date_model", "date_vision"],
    "decide": ["decision_model", "tag_threshold"],
}
# Fields added later: included in a key only when non-default, so existing caches stay valid.
OPTIONAL_FIELDS = {
    "classify": ["classify_samples", "classify_temperature"],
    "decide": ["decide_storage_path"],
}
DEPENDS = {
    "content": [],
    "examples": ["content"],
    "extract": ["content"],
    "classify": ["content", "examples", "extract"],
    "date": ["content"],
    "decide": ["content", "examples", "extract"],
}


# Stages whose prompts include the label options/guidance.
USES_OPTIONS = {"classify", "decide"}


def stage_keys(config: OmlxSettings, options_hash: str = "", salt: str = "") -> dict[str, str]:
    keys: dict[str, str] = {}
    for stage in PIPELINE:
        material = {
            "stage": stage,
            "prompts": PROMPTS_HASH,
            "inputs": INPUT_VERSION,
            "fields": {f: getattr(config, f) for f in STAGE_FIELDS[stage]}
            | {
                f: getattr(config, f)
                for f in OPTIONAL_FIELDS.get(stage, [])
                if getattr(config, f) != OmlxSettings.model_fields[f].default
            },
            "upstream": [keys[d] for d in DEPENDS[stage]],
        }
        if stage in USES_OPTIONS:
            material["options"] = options_hash
            if salt:  # force a fresh sample of the label-choosing stages (noise estimates)
                material["salt"] = salt
        digest = hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()
        keys[stage] = f"{stage}-{digest[:12]}"
    return keys


def dump(stage: str, state, seconds: float) -> dict:
    if stage == "content":
        out = {"content": state.content, "vision_text": state.vision_text, "text": state.text}
    elif stage == "examples":
        out = {"examples": state.examples}
    elif stage == "extract":
        out = {"facts": state.facts}
    elif stage == "classify":
        proposal = dict(state.proposal)
        if isinstance(proposal.get("document_date"), date):
            proposal["document_date"] = proposal["document_date"].isoformat()
        out = {"proposal": proposal}
    elif stage == "date":
        out = {"date": state.date.isoformat() if state.date else None, "date_set": state.date_set}
    else:
        out = {"decision": list(state.decision) if state.decision else None}
    return {**out, "seconds": seconds}


def load(stage: str, state, data: dict) -> None:
    if stage == "content":
        state.content, state.vision_text, state.text = (
            data["content"],
            data["vision_text"],
            data["text"],
        )
    elif stage == "examples":
        state.examples = data["examples"]
    elif stage == "extract":
        state.facts = data["facts"]
    elif stage == "classify":
        state.proposal = data["proposal"]
    elif stage == "date":
        state.date = date.fromisoformat(data["date"]) if data["date"] else None
        state.date_set = data["date_set"]
    else:
        state.decision = tuple(data["decision"]) if data["decision"] else None
    state.stats.seconds += data.get("seconds", 0.0)


def server_up(client: OmlxClient) -> bool:
    try:
        return client.session.get(f"{client.base_url}/v1/models", timeout=5).ok
    except Exception:  # noqa: BLE001
        return False


def wait_for_server(client: OmlxClient, timeout: float = 600) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server_up(client):
            return True
        time.sleep(10)
    return False


def retained_memory_gb(client: OmlxClient) -> float:
    """oMLX process memory not accounted for by loaded models (memory it failed to release)."""
    settings = client.session.get(f"{client.base_url}/admin/api/global-settings", timeout=30)
    status = client.session.get(f"{client.base_url}/v1/models/status", timeout=30)
    footprint = settings.json()["system"]["omlx_phys_footprint_bytes"]
    return (footprint - status.json()["current_model_memory"]) / 1e9


def restart_if_bloated(client: OmlxClient, threshold_gb: float = 2.0) -> None:
    """Restart oMLX when it holds much more memory than its loaded models.

    Long runs left oMLX holding ~9 GB with no model loaded, so the memory guard aborted prompts.
    A restart releases it. Restarts are only done when needed: rapid repeated restarts once
    left the server down.
    """
    if not wait_for_server(client):
        raise RuntimeError("oMLX server is not reachable")
    try:
        retained = retained_memory_gb(client)
    except Exception:  # noqa: BLE001 - stats unavailable: skip the restart
        return
    if retained < threshold_gb:
        return
    print(f"  restarting oMLX (holding {retained:.1f} GB beyond loaded models)", flush=True)
    try:
        client.session.post(f"{client.base_url}/admin/api/server/restart", timeout=30)
    except Exception:  # noqa: BLE001 - connection may drop as it restarts
        pass
    time.sleep(15)
    if not wait_for_server(client):
        raise RuntimeError("oMLX did not come back after restart")


def unload_others(client: OmlxClient, keep: set[str], timeout: float = 180) -> None:
    """Unload every model not in `keep` and wait until the unloads have completed."""

    def loaded() -> list[str]:
        status = client.session.get(f"{client.base_url}/v1/models/status", timeout=30).json()
        return [m["id"] for m in status["models"] if m["loaded"] and m["id"] not in keep]

    for model in loaded():
        client.unload(model)
    deadline = time.monotonic() + timeout
    while (remaining := loaded()) and time.monotonic() < deadline:
        time.sleep(3)
    if remaining:
        print(f"  warning: still loaded after {timeout:.0f}s: {remaining}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="dev")
    ap.add_argument("--system", required=True)
    ap.add_argument("--workers", type=int, default=2, help="concurrent requests per chat stage")
    ap.add_argument(
        "--decide-workers",
        type=int,
        default=1,
        help="concurrent decision requests (Clef runs out of memory with 2 on 16 GB)",
    )
    ap.add_argument("--set", action="append", default=[], help="OmlxSettings override key=value")
    ap.add_argument("--salt", default="", help="recompute classify/decide as a fresh sample")
    ap.add_argument(
        "--no-restart",
        dest="restart",
        action="store_false",
        help="don't restart oMLX before each stage (restarts release retained memory)",
    )
    args = ap.parse_args()

    config = OmlxSettings(url=OMLX_URL, api_key=OMLX_KEY, **parse_overrides(args.set))
    client = AgentClient(config.url, config.api_key, timeout=config.timeout)
    admin = OmlxClient()
    corpus = load_corpus()
    index = None
    if config.embedding_model and config.examples:
        embedding_model = config.embedding_model
        index = EmbeddingIndex(
            embed=lambda texts: client.embed(embedding_model, texts),
            load_documents=corpus_loader(corpus),
            cache_path=STAGES / "agent-index.json",
        )
    agent = OmlxAgent(config, client, example_provider=index)

    if args.ids == "dev":
        ids = json.loads((DATA / "dev.json").read_text())
    elif args.ids == "all":
        ids = corpus.sample
    elif args.ids == "heldout":
        dev = set(json.loads((DATA / "dev.json").read_text()))
        ids = [i for i in corpus.sample if i not in dev]
    else:
        ids = [int(i) for i in args.ids.split(",")]

    states = {}
    for doc_id in ids:
        doc = corpus.docs[doc_id]
        states[doc_id] = agent.new_state(
            doc["content"] or "",
            corpus.options,
            blank_metadata(doc),
            attachment=attachment_for(doc),
            document_id=doc_id,
        )
    errors: dict[int, str] = {}
    options_hash = hashlib.sha256(corpus.options.model_dump_json().encode()).hexdigest()[:12]
    keys = stage_keys(config, options_hash, args.salt)
    print(f"{args.system}: {len(ids)} documents; stage keys {keys}", flush=True)

    for stage in PIPELINE:
        cache_dir = CACHE / keys[stage]
        cache_dir.mkdir(parents=True, exist_ok=True)
        todo = []
        for doc_id, state in states.items():
            if doc_id in errors:
                continue
            path = cache_dir / f"{doc_id}.json"
            if path.exists():
                load(stage, state, json.loads(path.read_text()))
            else:
                todo.append(doc_id)
        model = agent.stage_model(stage)
        print(
            f"== {stage} ({model}): {len(todo)} to run, {len(ids) - len(todo)} cached", flush=True
        )
        if not todo:
            continue
        if model:
            if args.restart:
                restart_if_bloated(admin)
            unload_others(admin, {model, config.embedding_model or ""})

        def run(doc_id, stage=stage, cache_dir=cache_dir):
            state = states[doc_id]
            before = state.stats.seconds
            start = time.monotonic()
            try:
                agent.run_stage(stage, state)
            except Exception as exc:  # noqa: BLE001 - record and continue with other docs
                errors[doc_id] = f"{stage}: {type(exc).__name__}: {exc}"[:400]
                return doc_id, None
            seconds = state.stats.seconds - before or (time.monotonic() - start)
            (cache_dir / f"{doc_id}.json").write_text(json.dumps(dump(stage, state, seconds)))
            return doc_id, seconds

        workers = args.decide_workers if stage == "decide" else args.workers
        with ThreadPoolExecutor(workers) as pool:
            for n, (doc_id, seconds) in enumerate(pool.map(run, todo), 1):
                status = f"{seconds:.1f}s" if seconds is not None else errors[doc_id][:100]
                print(f"  [{n}/{len(todo)}] {doc_id} {status}", flush=True)

    out = RUNS / f"{args.system}.jsonl"
    out.unlink(missing_ok=True)
    for doc_id, state in states.items():
        pred = Prediction(doc_id=doc_id, system=args.system, latency_s=state.stats.seconds)
        if doc_id in errors:
            pred.error = errors[doc_id]
        else:
            try:
                result = agent.finish(state)
                pred.title = result.title
                pred.document_date = (
                    result.document_date.isoformat() if result.document_date else None
                )
                pred.document_type_id = result.document_type_id
                pred.tag_ids = result.tag_ids
                pred.correspondent_id = result.correspondent_id
                pred.new_correspondent_name = result.new_correspondent_name
                pred.storage_path_id = result.storage_path_id
            except Exception as exc:  # noqa: BLE001
                pred.error = f"finish: {exc}"[:400]
        append_prediction(args.system, pred)
    print(f"wrote {out} ({len(errors)} errors)")


if __name__ == "__main__":
    main()
