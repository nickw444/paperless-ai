"""Tests for the local oMLX categorization pipeline (fakes injected, no patching)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from config.settings import OmlxSettings
from llm.omlx.agent import OmlxAgent, coerce_date, match_correspondent
from llm.omlx.client import CallStats, OmlxClient, OmlxError, parse_json_answer
from llm.omlx.prompts import NONE_CHOICE, classify_schema, decision_questions
from llm.omlx.retrieval import EmbeddingIndex, LabelledDocument
from llm.schemas import AvailableOptions, CurrentMetadata, EntityOption, GuidedEntityOption
from paperless.models import DocumentAttachment

OPTIONS = AvailableOptions(
    document_types=[
        GuidedEntityOption(id=1, name="Bill", use_when="Requests payment"),
        GuidedEntityOption(id=2, name="Receipt", use_when="Proof of payment"),
    ],
    tags=[
        GuidedEntityOption(id=10, name="Utilities", use_when="Utility bills"),
        GuidedEntityOption(id=11, name="Tax", use_when="Tax affairs"),
    ],
    correspondents=[
        EntityOption(id=100, name="Example Water"),
        EntityOption(id=101, name="GADGET STORE"),
    ],
    storage_paths=[
        GuidedEntityOption(id=20, name="Nick", use_when="Addressed to Nick"),
        GuidedEntityOption(id=21, name="Household", use_when="Joint"),
    ],
)


# ---------------------------------------------------------------- client


class FakeResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200):
        self._payload = payload
        self.status_code = status
        self.ok = status < 400
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    def __init__(self, responses: list[FakeResponse]):
        self.headers: dict[str, str] = {}
        self.responses = responses
        self.requests: list[tuple[str, dict]] = []

    def post(self, url: str, json: dict | None = None, timeout: float = 0) -> FakeResponse:  # noqa: A002
        del timeout
        self.requests.append((url, json))
        return self.responses.pop(0)


def chat_response(content: str, usage: dict | None = None) -> FakeResponse:
    return FakeResponse({"choices": [{"message": {"content": content}}], "usage": usage or {}})


def test_client_sets_bearer_header_and_uses_json_schema_when_not_thinking():
    session = FakeSession([chat_response('{"a": 1}', {"prompt_tokens": 5, "completion_tokens": 2})])
    client = OmlxClient("http://omlx:8000/", "secret", session=session)
    stats = CallStats()

    result = client.chat_json("m", "hi", {"type": "object"}, stats=stats)

    assert result == {"a": 1}
    assert session.headers["Authorization"] == "Bearer secret"
    url, body = session.requests[0]
    assert url == "http://omlx:8000/v1/chat/completions"
    assert body["response_format"]["type"] == "json_schema"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert (stats.input_tokens, stats.output_tokens, stats.calls) == (5, 2, 1)


def test_client_thinking_mode_puts_schema_in_prompt_and_parses_after_reasoning():
    session = FakeSession([chat_response('<think>hmm</think>\n```json\n{"a": 2}\n```')])
    client = OmlxClient("http://omlx", session=session)

    result = client.chat_json(
        "m", "classify", {"type": "object"}, thinking=True, sampling={"temperature": 0.6}
    )

    assert result == {"a": 2}
    body = session.requests[0][1]
    assert "response_format" not in body
    assert body["temperature"] == 0.6
    assert "JSON Schema" in body["messages"][0]["content"]


def test_client_raises_on_http_error():
    client = OmlxClient("http://omlx", session=FakeSession([FakeResponse({"e": 1}, status=500)]))
    with pytest.raises(OmlxError, match="500"):
        client.chat_text("m", "hi")


def test_parse_json_answer_rejects_non_objects():
    with pytest.raises(ValueError):
        parse_json_answer("[1, 2]")


# ---------------------------------------------------------------- helpers


def test_match_correspondent_exact_and_normalized():
    assert match_correspondent("example water", OPTIONS) == 100
    assert match_correspondent("Gadget Store Group Pty Ltd", OPTIONS) == 101
    assert match_correspondent("Unknown Shop", OPTIONS) is None
    assert match_correspondent(None, OPTIONS) is None


def test_coerce_date():
    assert coerce_date("2024-05-01") == date(2024, 5, 1)
    assert coerce_date("issued 2024-02-30") is None
    assert coerce_date(None) is None


def test_classify_schema_constrains_names():
    schema = classify_schema(OPTIONS)
    assert schema["properties"]["tags"]["items"]["enum"] == ["Utilities", "Tax"]
    type_enum = schema["properties"]["document_type"]["anyOf"][0]["enum"]
    assert type_enum == ["Bill", "Receipt"]


def test_decision_questions_cover_type_and_each_tag():
    questions = decision_questions(OPTIONS)
    assert [q["name"] for q in questions] == ["document_type", "tag:10", "tag:11"]
    assert questions[0]["choices"][-1]["value"] == NONE_CHOICE


# ---------------------------------------------------------------- agent


class FakeOmlx:
    """Scripted stand-in for OmlxClient."""

    def __init__(
        self,
        *,
        classify: dict,
        facts: dict | None = None,
        decisions: dict | None = None,
        correspondent_match: str = NONE_CHOICE,
    ):
        self.classify = classify
        self.correspondent_match = correspondent_match
        self.date_answer = "2024-05-03"
        self.facts = facts or {"issuer": "Example Water", "title": "Water bill"}
        self.decision_answers = decisions
        self.calls: list[tuple[str, str]] = []
        self.vision_text = "DOCUMENT: Example Water bill"

    def chat_text(self, model, content, *, stats=None, **params):
        del params
        self.calls.append(("vision", model))
        if stats:
            stats.add(model, {"prompt_tokens": 1}, 0.1)
        return self.vision_text

    def chat_json(self, model, content, schema, *, stats=None, **kwargs):
        del kwargs
        props = schema["properties"]
        kind = (
            "extract"
            if "issuer" in props
            else "match"
            if "match" in props
            else "date"
            if "evidence" in props
            else "classify"
        )
        self.calls.append((kind, model))
        if stats:
            stats.add(model, {"prompt_tokens": 10, "completion_tokens": 5}, 0.5)
        if kind == "date":
            self.date_content = content
            return {"evidence": "Issued 3 May 2024", "document_date": self.date_answer}
        if kind == "match":
            assert self.correspondent_match in props["match"]["enum"]
            return {"match": self.correspondent_match}
        return self.facts if kind == "extract" else self.classify

    def decisions(self, model, state, questions, *, stats=None):
        del state, questions
        self.calls.append(("decide", model))
        if stats:
            stats.add(model, {"input_tokens": 20}, 0.2)
        return self.decision_answers


class FakeExamples:
    def __init__(self):
        self.calls = []

    def examples(self, document_id, filename, content, k):
        self.calls.append((document_id, filename, k))
        return [{"filename": "old bill.pdf", "correspondent": "Example Water"}]


CLASSIFY_ANSWER = {
    "title": "Example Water Bill - May 2024",
    "document_date": "2024-05-03",
    "document_type": "Receipt",
    "tags": ["Tax"],
    "correspondent": "Example Water Corporation",
    "storage_path": "Household",
}


def test_agent_combines_chat_proposal_with_decision_model_type_and_tags():
    fake = FakeOmlx(
        classify=CLASSIFY_ANSWER,
        decisions={
            "document_type": {"choice": "Bill"},
            "tag:10": {"probability": 0.91},
            "tag:11": {"probability": 0.12},
        },
    )
    examples = FakeExamples()
    agent = OmlxAgent(OmlxSettings(), fake, example_provider=examples, render_pages=None)

    result = agent.categorize_document(
        "Example Water account for 33 Example St. Amount due $120." * 5,
        OPTIONS,
        CurrentMetadata(title="scan.pdf"),
        document_id=42,
    )

    assert result.error is None
    out = result.output
    assert out.title == "Example Water Bill - May 2024"
    assert out.document_date == date(2024, 5, 3)
    assert out.document_type_id == 1  # decision model overrides chat's "Receipt"
    assert out.tag_ids == [10]  # threshold 0.5 on decision probabilities
    assert out.correspondent_id == 100  # normalized match of "Example Water Corporation"
    assert out.new_correspondent_name is None
    assert out.storage_path_id == 21
    assert out.content is None  # OCR was usable, nothing to replace
    assert examples.calls == [(42, "scan.pdf", 8)]
    assert [c[0] for c in fake.calls] == ["extract", "classify", "date", "decide"]
    assert result.usage_metadata.provider == "omlx"
    assert result.usage_metadata.num_turns == 4


def test_agent_without_decision_model_uses_chat_type_and_tags_and_new_correspondent():
    fake = FakeOmlx(classify={**CLASSIFY_ANSWER, "correspondent": "Brand New Plumbing"})
    agent = OmlxAgent(OmlxSettings(decision_model=None), fake, render_pages=None)

    result = agent.categorize_document("x" * 500, OPTIONS, CurrentMetadata(title="a.pdf"))

    out = result.output
    assert out.document_type_id == 2
    assert out.tag_ids == [11]
    assert out.correspondent_id is None
    assert out.new_correspondent_name == "Brand New Plumbing"
    assert "decide" not in [c[0] for c in fake.calls]
    assert "match" in [c[0] for c in fake.calls]


def test_agent_maps_new_correspondent_to_existing_when_model_confirms_match():
    fake = FakeOmlx(
        classify={**CLASSIFY_ANSWER, "correspondent": "Gadget Store Home"},
        correspondent_match="GADGET STORE",
    )
    agent = OmlxAgent(OmlxSettings(decision_model=None), fake, render_pages=None)

    result = agent.categorize_document("x" * 500, OPTIONS, CurrentMetadata(title="a.pdf"))

    assert result.output.correspondent_id == 101
    assert result.output.new_correspondent_name is None


def test_correspondent_candidates_prefer_example_correspondents_and_initialisms():
    from llm.omlx.agent import correspondent_candidates

    options = AvailableOptions(
        correspondents=[
            EntityOption(id=1, name="ENB"),
            EntityOption(id=2, name="Zebra Co"),
            EntityOption(id=3, name="Acme"),
        ]
    )
    candidates = correspondent_candidates(
        "Example National Bank", [{"correspondent": "Acme"}], options, limit=2
    )
    assert [c.name for c in candidates] == ["Acme", "ENB"]


def test_agent_reads_image_attachments_with_vision_model_and_returns_content(tmp_path: Path):
    fake = FakeOmlx(classify=CLASSIFY_ANSWER, decisions={"document_type": {"choice": NONE_CHOICE}})
    rendered = []

    def render(path, mime):
        rendered.append((path, mime))
        return [b"png-bytes"]

    agent = OmlxAgent(OmlxSettings(), fake, render_pages=render)
    attachment = DocumentAttachment(
        path=str(tmp_path / "photo.jpg"),
        source="original",
        mime_type="image/jpeg",
        filename="p.jpg",
    )

    result = agent.categorize_document("", OPTIONS, CurrentMetadata(title="p.jpg"), attachment)

    assert result.error is None
    assert rendered == [(attachment.path, "image/jpeg")]
    assert fake.calls[0] == ("vision", "Qwen3.5-9B-MLX-4bit")
    assert result.output.content == "DOCUMENT: Example Water bill"
    assert result.output.document_type_id is None
    assert result.output.tag_ids == []


def test_agent_reports_error_without_content():
    agent = OmlxAgent(OmlxSettings(), FakeOmlx(classify=CLASSIFY_ANSWER), render_pages=None)
    result = agent.categorize_document("  ", OPTIONS, CurrentMetadata(title="blank.pdf"))
    assert result.output is None
    assert "no OCR" in result.error


def test_agent_reports_model_failures_as_errors():
    class FailingOmlx(FakeOmlx):
        def chat_json(self, *args, **kwargs):
            raise OmlxError("server unavailable")

    agent = OmlxAgent(OmlxSettings(), FailingOmlx(classify={}), render_pages=None)
    result = agent.categorize_document("x" * 500, OPTIONS, CurrentMetadata(title="a.pdf"))
    assert result.output is None
    assert "server unavailable" in result.error


# ---------------------------------------------------------------- retrieval


def _docs(modified: str = "2024-01-01") -> list[LabelledDocument]:
    return [
        LabelledDocument(1, "water1.pdf", "water bill", modified, "Bill", ["Util"], "SW", "Nick"),
        LabelledDocument(2, "water2.pdf", "water bill again", modified, "Bill", [], "SW", "Nick"),
        LabelledDocument(3, "tv.pdf", "television receipt", modified, "Receipt", [], "JB", None),
    ]


def _embed(texts: list[str]) -> list[list[float]]:
    return [[1.0, 0.0] if "water" in t else [0.0, 1.0] for t in texts]


def test_embedding_index_excludes_query_document_and_ranks_by_similarity(tmp_path: Path):
    index = EmbeddingIndex(embed=_embed, load_documents=_docs, cache_path=tmp_path / "idx.json")

    rows = index.examples(1, "water1.pdf", "water bill", k=2)

    assert [r["filename"] for r in rows] == ["water2.pdf", "tv.pdf"]
    assert rows[0]["correspondent"] == "SW"
    assert rows[0]["similarity"] == pytest.approx(1.0)


def test_embedding_index_reuses_cache_and_reembeds_changed_documents(tmp_path: Path):
    calls: list[int] = []

    def counting_embed(texts):
        calls.append(len(texts))
        return _embed(texts)

    cache = tmp_path / "idx.json"
    EmbeddingIndex(embed=counting_embed, load_documents=_docs, cache_path=cache).refresh()
    EmbeddingIndex(embed=counting_embed, load_documents=_docs, cache_path=cache).refresh()
    changed = lambda: _docs()[:2] + [_docs("2025-01-01")[2]]  # noqa: E731
    EmbeddingIndex(embed=counting_embed, load_documents=changed, cache_path=cache).refresh()

    assert calls == [3, 1]


def test_embedding_index_embeds_unknown_query_documents():
    index = EmbeddingIndex(embed=_embed, load_documents=_docs)
    rows = index.examples(None, "new.pdf", "a water bill", k=1)
    assert rows[0]["filename"] in {"water1.pdf", "water2.pdf"}


def test_email_documents_get_email_note_in_prompts():
    from llm.omlx.prompts import (
        EMAIL_NOTE,
        build_classify_prompt,
        build_decision_state,
        looks_like_email,
    )

    email = "From: Example Energy <bills@example.com>\nSubject: Your bill is ready\nTo: me\n\nHi"
    letter = "Example Energy\n123 Street\nInvoice 42\nAmount due $10"
    assert looks_like_email(email)
    assert not looks_like_email(letter)

    prompt = build_classify_prompt(
        options=OPTIONS, current=CurrentMetadata(title="x"), content=email, facts=None, examples=[]
    )
    assert EMAIL_NOTE in prompt
    assert EMAIL_NOTE in build_decision_state(filename="x", facts=None, content=email, examples=[])
    assert EMAIL_NOTE not in build_decision_state(
        filename="x", facts=None, content=letter, examples=[]
    )


def test_date_stage_overrides_classifier_date_and_can_be_disabled():
    fake = FakeOmlx(classify=CLASSIFY_ANSWER)
    fake.date_answer = None
    agent = OmlxAgent(OmlxSettings(decision_model=None), fake, render_pages=None)
    result = agent.categorize_document("x" * 500, OPTIONS, CurrentMetadata(title="a.pdf"))
    assert result.output.document_date is None  # date stage found no issue date

    fake = FakeOmlx(classify=CLASSIFY_ANSWER)
    agent = OmlxAgent(OmlxSettings(decision_model=None, date_model=None), fake, render_pages=None)
    result = agent.categorize_document("x" * 500, OPTIONS, CurrentMetadata(title="a.pdf"))
    assert result.output.document_date == date(2024, 5, 3)
    assert "date" not in [c[0] for c in fake.calls]


def test_date_stage_sees_first_page_and_pages_render_once(tmp_path: Path):
    fake = FakeOmlx(classify=CLASSIFY_ANSWER)
    renders = []

    def render(path, mime):
        renders.append(path)
        return [b"page1", b"page2"]

    agent = OmlxAgent(OmlxSettings(decision_model=None), fake, render_pages=render)
    attachment = DocumentAttachment(
        path=str(tmp_path / "scan.jpg"), source="original", mime_type="image/jpeg", filename="s.jpg"
    )

    agent.categorize_document("", OPTIONS, CurrentMetadata(title="s.jpg"), attachment)

    assert renders == [attachment.path]  # vision + date stages share one rendering
    assert isinstance(fake.date_content, list)
    assert [part["type"] for part in fake.date_content] == ["text", "image_url"]


def test_client_swap_models_unloads_previous_model_on_switch():
    ok = lambda: chat_response("{}")  # noqa: E731
    decision = FakeResponse({"answers": []})
    session = FakeSession([ok(), FakeResponse({}), decision, FakeResponse({}), ok(), ok()])
    client = OmlxClient("http://omlx", session=session, swap_models=True)

    client.chat_text("chat-model", "a")
    client.decisions("decision-model", "s", [])
    client.chat_text("chat-model", "b")
    client.chat_text("chat-model", "c")

    urls = [url.removeprefix("http://omlx") for url, _ in session.requests]
    assert urls == [
        "/v1/chat/completions",
        "/v1/models/chat-model/unload",
        "/v1/decisions",
        "/v1/models/decision-model/unload",
        "/v1/chat/completions",
        "/v1/chat/completions",
    ]


def test_client_does_not_unload_without_swap_models():
    session = FakeSession([chat_response("{}"), FakeResponse({"answers": []})])
    client = OmlxClient("http://omlx", session=session)
    client.chat_text("chat-model", "a")
    client.decisions("decision-model", "s", [])
    assert all("unload" not in url for url, _ in session.requests)


def test_staged_api_matches_categorize_document():
    from llm.omlx.agent import STAGES

    decisions = {"document_type": {"choice": "Bill"}, "tag:10": {"probability": 0.9}}
    whole = OmlxAgent(
        OmlxSettings(), FakeOmlx(classify=CLASSIFY_ANSWER, decisions=decisions), render_pages=None
    ).categorize_document("x" * 500, OPTIONS, CurrentMetadata(title="a.pdf"))

    agent = OmlxAgent(
        OmlxSettings(), FakeOmlx(classify=CLASSIFY_ANSWER, decisions=decisions), render_pages=None
    )
    state = agent.new_state("x" * 500, OPTIONS, CurrentMetadata(title="a.pdf"))
    for stage in STAGES:
        agent.run_stage(stage, state)

    assert agent.finish(state) == whole.output
    assert agent.stage_model("decide") == "clef-flash-4bit"
    assert agent.stage_model("examples") is None


def test_client_retries_busy_model_then_succeeds():
    session = FakeSession([FakeResponse({"error": "busy"}, status=409), chat_response('{"a": 1}')])
    sleeps = []
    client = OmlxClient("http://omlx", session=session, sleep=sleeps.append)
    assert client.chat_json("m", "hi", {"type": "object"}) == {"a": 1}
    assert sleeps == [2]


def test_client_gives_up_after_busy_retries():
    session = FakeSession([FakeResponse({"error": "busy"}, status=409) for _ in range(3)])
    client = OmlxClient(
        "http://omlx", session=session, busy_retry_delays=(1, 1), sleep=lambda s: None
    )
    with pytest.raises(OmlxError, match="409"):
        client.chat_text("m", "hi")


def test_client_unloads_and_retries_once_on_memory_guard_rejection():
    guard = FakeResponse({"error": {"message": "oMLX prefill memory guard rejected"}}, status=400)
    session = FakeSession([guard, FakeResponse({}), chat_response('{"a": 1}')])
    client = OmlxClient("http://omlx", session=session, sleep=lambda s: None)

    assert client.chat_json("qwen", "hi", {"type": "object"}) == {"a": 1}
    urls = [url.removeprefix("http://omlx") for url, _ in session.requests]
    assert urls == ["/v1/chat/completions", "/v1/models/qwen/unload", "/v1/chat/completions"]


def test_client_memory_guard_retry_happens_only_once():
    guard = lambda: FakeResponse({"error": "prefill memory guard"}, status=400)  # noqa: E731
    session = FakeSession([guard(), FakeResponse({}), guard()])
    client = OmlxClient("http://omlx", session=session, sleep=lambda s: None)
    with pytest.raises(OmlxError, match="memory guard"):
        client.chat_text("qwen", "hi")


def test_client_retries_when_model_cannot_load_yet():
    session = FakeSession([FakeResponse({"error": "cannot load"}, status=507), chat_response("ok")])
    sleeps = []
    client = OmlxClient("http://omlx", session=session, sleep=sleeps.append)
    assert client.chat_text("m", "hi") == "ok"
    assert sleeps == [2]


def test_client_retries_request_aborted_by_unload_reported_with_status_200():
    aborted = FakeResponse(
        {"error": {"message": "Request aborted because model 'm' is being unloaded"}}
    )
    session = FakeSession([aborted, chat_response("ok")])
    sleeps = []
    client = OmlxClient("http://omlx", session=session, sleep=sleeps.append)
    assert client.chat_text("m", "hi") == "ok"
    assert sleeps == [2]


def test_client_raises_on_error_body_with_status_200():
    session = FakeSession([FakeResponse({"error": {"message": "something else"}})])
    client = OmlxClient("http://omlx", session=session)
    with pytest.raises(OmlxError, match="something else"):
        client.chat_text("m", "hi")


def test_vote_proposals_majority_per_field_and_tags_individually():
    from llm.omlx.agent import vote_proposals

    base = {
        "title": "t1",
        "document_date": None,
        "document_type_id": 1,
        "tag_ids": [10],
        "correspondent_id": 100,
        "new_correspondent_name": None,
        "storage_path_id": 20,
    }
    voted = vote_proposals(
        [
            base,
            {**base, "title": "t2", "storage_path_id": 21, "tag_ids": [10, 11]},
            {
                **base,
                "title": "t3",
                "storage_path_id": 21,
                "correspondent_id": None,
                "new_correspondent_name": "Other",
            },
        ]
    )
    assert voted["storage_path_id"] == 21
    assert voted["correspondent_id"] == 100
    assert voted["tag_ids"] == [10]
    assert voted["title"] == "t1"


def test_classify_samples_votes_and_decision_can_choose_storage_path():
    fake = FakeOmlx(
        classify=CLASSIFY_ANSWER,
        decisions={
            "document_type": {"choice": "Bill"},
            "storage_path": {"choice": "Nick"},
            "tag:10": {"probability": 0.9},
        },
    )
    agent = OmlxAgent(
        OmlxSettings(classify_samples=3, decide_storage_path=True), fake, render_pages=None
    )
    result = agent.categorize_document("x" * 500, OPTIONS, CurrentMetadata(title="a.pdf"))
    assert [c[0] for c in fake.calls].count("classify") == 3
    assert result.output.storage_path_id == 20  # decision model overrides chat's Household
