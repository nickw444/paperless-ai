"""Shared helpers for the local-inference evaluation."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

from config.metadata_guidance import build_guided_options, load_metadata_guidance_from_mapping
from llm.schemas import AvailableOptions, CurrentMetadata, EntityOption

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RUNS = DATA / "runs"
STAGES = DATA / "stages"

load_dotenv(ROOT.parent / ".env")
OMLX_URL = os.environ.get("OMLX_URL", "http://localhost:8000")
OMLX_KEY = os.environ.get("OMLX_API_KEY", "")
# Production guidance lives in the git-ignored config.yaml (copied from prod-config.yaml).
GUIDANCE_FILE = Path(os.environ.get("EVAL_GUIDANCE_FILE", ROOT.parent / "config.yaml"))


class _Entity:
    def __init__(self, d: dict):
        self.id = d["id"]
        self.name = d["name"]


@dataclass
class Corpus:
    docs: dict[int, dict]
    taxonomy: dict[str, list[dict]]
    sample: list[int]
    options: AvailableOptions

    def name(self, kind: str, entity_id: int | None) -> str | None:
        if entity_id is None:
            return None
        for e in self.taxonomy[kind]:
            if e["id"] == entity_id:
                return e["name"]
        return f"?{entity_id}"


def load_corpus() -> Corpus:
    docs = {d["id"]: d for d in map(json.loads, (DATA / "corpus.jsonl").open())}
    taxonomy = json.loads((DATA / "taxonomy.json").read_text())
    sample = json.loads((DATA / "sample.json").read_text())
    raw = yaml.safe_load(GUIDANCE_FILE.read_text())["metadata_guidance"]
    guidance = load_metadata_guidance_from_mapping(raw, path=GUIDANCE_FILE)
    options = AvailableOptions(
        document_types=build_guided_options(
            [_Entity(e) for e in taxonomy["document_types"]], guidance.document_types
        ),
        tags=build_guided_options([_Entity(e) for e in taxonomy["tags"]], guidance.tags),
        correspondents=[
            EntityOption(id=e["id"], name=e["name"]) for e in taxonomy["correspondents"]
        ],
        storage_paths=build_guided_options(
            [_Entity(e) for e in taxonomy["storage_paths"]], guidance.storage_paths
        ),
    )
    return Corpus(docs=docs, taxonomy=taxonomy, sample=sample, options=options)


def blank_metadata(doc: dict) -> CurrentMetadata:
    """What the model sees as 'current' metadata: only the original filename.

    Existing labels are hidden so we measure classification, not copying.
    """
    return CurrentMetadata(title=doc["original_file_name"])


def doc_dir(doc_id: int) -> Path:
    return DATA / "files" / str(doc_id)


def original_file(doc_id: int) -> Path:
    return next(doc_dir(doc_id).glob("original.*"))


def page_images(doc_id: int) -> list[Path]:
    return sorted(doc_dir(doc_id).glob("page-*.png"))


@dataclass
class Prediction:
    doc_id: int
    system: str
    title: str | None = None
    document_date: str | None = None
    document_type_id: int | None = None
    tag_ids: list[int] = field(default_factory=list)
    correspondent_id: int | None = None
    new_correspondent_name: str | None = None
    storage_path_id: int | None = None
    latency_s: float = 0.0
    error: str | None = None
    extra: dict = field(default_factory=dict)


def append_prediction(system: str, pred: Prediction) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / f"{system}.jsonl").open("a") as f:
        f.write(json.dumps(asdict(pred)) + "\n")


def done_ids(system: str) -> set[int]:
    path = RUNS / f"{system}.jsonl"
    if not path.exists():
        return set()
    return {json.loads(line)["doc_id"] for line in path.open() if not json.loads(line)["error"]}


def load_predictions(system: str) -> dict[int, dict]:
    out = {}
    for line in (RUNS / f"{system}.jsonl").open():
        p = json.loads(line)
        out[p["doc_id"]] = p  # last write wins (retries)
    return out


class OmlxClient:
    """Thin OpenAI-compatible client for the oMLX server."""

    def __init__(self, session: requests.Session | None = None, base_url: str = OMLX_URL):
        self.session = session or requests.Session()
        self.session.headers["Authorization"] = f"Bearer {OMLX_KEY}"
        self.base_url = base_url

    def post(self, path: str, body: dict, timeout: float = 600) -> tuple[dict, float]:
        start = time.monotonic()
        r = self.session.post(f"{self.base_url}{path}", json=body, timeout=timeout)
        elapsed = time.monotonic() - start
        if not r.ok:
            raise RuntimeError(f"{r.status_code}: {r.text[:500]}")
        return r.json(), elapsed

    def chat(self, model: str, messages: list[dict], **kwargs) -> tuple[dict, float]:
        return self.post("/v1/chat/completions", {"model": model, "messages": messages, **kwargs})

    def decisions(self, model: str, input_, questions: list[dict]) -> tuple[dict, float]:
        return self.post("/v1/decisions", {"model": model, "input": input_, "questions": questions})

    def unload(self, model: str) -> None:
        self.session.post(f"{self.base_url}/v1/models/{model}/unload", timeout=60)
