"""Local document categorization pipeline backed by an oMLX server.

Stages per document:
1. content   Paperless OCR; documents with little/no OCR (or image files) are transcribed or
             described by a vision model from rendered page images.
2. examples  similar already-labelled documents from the archive (embedding retrieval), shown
             to the models as hints about this archive's conventions.
3. facts     a chat model extracts issuer, recipients, kind, date, addresses, etc.
4. classify  a chat model proposes title, date, correspondent, storage path (and type/tags).
5. decide    a decision model (e.g. Clef) picks document type and tags from option
             probabilities; this overrides the chat model's type/tags when configured.
"""

from __future__ import annotations

import base64
import difflib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from pydantic import ValidationError

from config.settings import OmlxSettings
from llm.omlx.client import CallStats, OmlxClient, OmlxError
from llm.omlx.prompts import (
    NONE_CHOICE,
    VISION_PROMPT,
    build_classify_prompt,
    build_correspondent_check_prompt,
    build_date_prompt,
    build_decision_state,
    build_extract_prompt,
    classify_schema,
    correspondent_check_schema,
    date_schema,
    decision_questions,
    extract_schema,
)
from llm.omlx.retrieval import ExampleProvider
from llm.schemas import (
    AgentCategorizationResult,
    AvailableOptions,
    CategorizationAgentOutput,
    CurrentMetadata,
    validate_agent_output,
)
from llm.usage import AgentUsageMetadata
from paperless.models import DocumentAttachment

PageRenderer = Callable[[str, str], list[bytes]]
MAX_VISION_PAGES = 2


def render_pages_with_pymupdf(path: str, mime_type: str, max_pages: int = 3) -> list[bytes]:
    """Render the first pages of a PDF or image file to PNG bytes (long edge <= 1600px)."""
    import pymupdf  # imported lazily so the Codex backend does not need it

    pages = []
    with pymupdf.open(path) as source:
        for index, page in enumerate(source):
            if index >= max_pages:
                break
            zoom = min(150 / 72, 1600 / max(page.rect.width, page.rect.height))
            pages.append(page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png"))
    return pages


def _norm_name(name: str) -> str:
    name = re.sub(r"\b(pty|ltd|limited|inc|llc|the|australia|group)\b", "", name.lower())
    return re.sub(r"[^a-z0-9]", "", name)


def match_correspondent(name: str | None, options: AvailableOptions) -> int | None:
    """Map a correspondent name to an existing option id (exact, then normalized containment)."""
    if not name or not name.strip():
        return None
    lower = name.strip().lower()
    for option in options.correspondents:
        if option.name.lower() == lower:
            return option.id
    target = _norm_name(name)
    if len(target) < 3:
        return None
    best = None
    for option in options.correspondents:
        candidate = _norm_name(option.name)
        if len(candidate) >= 3 and (candidate in target or target in candidate):
            if best is None or len(candidate) > len(_norm_name(best.name)):
                best = option
    return best.id if best else None


def correspondent_candidates(
    name: str, examples: list[dict], options: AvailableOptions, limit: int = 12
) -> list:
    """Existing correspondents that could be the same organisation as `name`.

    Combines the correspondents of similar documents with the closest names by string
    similarity and shared words (abbreviations are caught by the model, not here).
    """
    by_name = {o.name: o for o in options.correspondents}
    picked: dict[int, Any] = {}
    for example in examples:
        option = by_name.get(example.get("correspondent") or "")
        if option is not None:
            picked.setdefault(option.id, option)
    target = _norm_name(name)
    words = set(re.findall(r"[a-z0-9]+", name.lower())) - {"pty", "ltd", "limited", "the"}

    def score(option) -> float:
        candidate = _norm_name(option.name)
        ratio = difflib.SequenceMatcher(None, target, candidate).ratio() if target else 0.0
        shared = words & set(re.findall(r"[a-z0-9]+", option.name.lower()))
        initials = "".join(w[0] for w in re.findall(r"[a-z0-9]+", name.lower()))
        return ratio + 0.5 * len(shared) + (1.0 if candidate and candidate == initials else 0)

    for option in sorted(options.correspondents, key=score, reverse=True):
        if len(picked) >= limit:
            break
        picked.setdefault(option.id, option)
    return list(picked.values())[:limit]


def storage_path_question(options: AvailableOptions) -> dict[str, Any]:
    """Decision-model question choosing the storage path from the addressee/owner."""
    choices = []
    for o in options.storage_paths:
        rules = " ".join(
            part
            for part in (
                f"Use when: {o.use_when}" if o.use_when else "",
                f"Avoid when: {o.avoid_when}" if o.avoid_when else "",
            )
            if part
        )
        choices.append({"value": o.name, **({"description": rules} if rules else {})})
    choices.append(
        {
            "value": NONE_CHOICE,
            "description": "It names no addressee or owner, or does not clearly belong to one.",
        }
    )
    return {
        "type": "choice",
        "name": "storage_path",
        "instructions": "Whose document is this? Decide from who this document is addressed to "
        "or issued for (name on the letter, account holder, customer, patient).",
        "choices": choices,
    }


def vote_proposals(proposals: list[dict[str, Any]]) -> dict[str, Any]:
    """Majority vote per field across classifier samples (first sample breaks ties).

    Tags are voted individually. The title comes from the first sample that agrees with the
    winning correspondent.
    """
    if len(proposals) == 1:
        return proposals[0]

    def winner(values: list) -> Any:
        counts: dict[str, int] = {}
        for v in values:
            counts[repr(v)] = counts.get(repr(v), 0) + 1
        best = max(counts.values())
        return next(v for v in values if counts[repr(v)] == best)

    out = dict(proposals[0])
    for key in ("document_type_id", "storage_path_id", "document_date"):
        out[key] = winner([p[key] for p in proposals])
    corr = winner([(p["correspondent_id"], p["new_correspondent_name"]) for p in proposals])
    out["correspondent_id"], out["new_correspondent_name"] = corr
    tag_counts: dict[int, int] = {}
    for p in proposals:
        for t in p["tag_ids"]:
            tag_counts[t] = tag_counts.get(t, 0) + 1
    out["tag_ids"] = sorted(t for t, n in tag_counts.items() if n * 2 > len(proposals))
    out["title"] = next(
        p["title"]
        for p in proposals
        if (p["correspondent_id"], p["new_correspondent_name"]) == corr
    )
    return out


def coerce_date(value: Any) -> date | None:
    match = re.search(r"\d{4}-\d{2}-\d{2}", str(value or ""))
    if not match:
        return None
    try:
        return date.fromisoformat(match.group())
    except ValueError:
        return None


class _LazyPages:
    """Renders an attachment's pages at most once per document, on first use."""

    def __init__(self, render: PageRenderer | None, attachment: DocumentAttachment | None):
        self._render = render
        self._attachment = attachment
        self._pages: list[bytes] | None = None

    def get(self) -> list[bytes]:
        if self._pages is None:
            self._pages = []
            if self._render is not None and self._attachment is not None:
                try:
                    self._pages = self._render(self._attachment.path, self._attachment.mime_type)
                except Exception:  # noqa: BLE001 - unreadable file: continue text-only
                    self._pages = []
        return self._pages


def _image_part(png: bytes) -> dict[str, Any]:
    url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
    return {"type": "image_url", "image_url": {"url": url}}


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n\n[Content truncated at {max_chars} characters]"


STAGES = ("content", "examples", "extract", "classify", "date", "decide")


@dataclass
class DocumentState:
    """Inputs and intermediate results for one document as it moves through the stages."""

    ocr: str
    options: AvailableOptions
    current: CurrentMetadata
    attachment: DocumentAttachment | None
    document_id: int | None
    pages: _LazyPages
    filename: str
    stats: CallStats = field(default_factory=CallStats)
    content: str = ""
    vision_text: str | None = None
    text: str = ""
    examples: list[dict] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    proposal: dict[str, Any] = field(default_factory=dict)
    date: date | None = None
    date_set: bool = False
    # (document_type_id, tag_ids) or, with decide_storage_path, (..., storage_path_id)
    decision: tuple | None = None


class OmlxAgent:
    """DocumentCategorizer that runs the local multi-stage pipeline."""

    def __init__(
        self,
        config: OmlxSettings,
        client: OmlxClient,
        *,
        example_provider: ExampleProvider | None = None,
        render_pages: PageRenderer | None = render_pages_with_pymupdf,
        max_retries: int = 2,
    ):
        self.config = config
        self.client = client
        self.example_provider = example_provider
        self.render_pages = render_pages
        self.max_retries = max_retries

    # ------------------------------------------------------------------ public API

    def categorize_document(
        self,
        ocr_content: str,
        available_options: AvailableOptions,
        current_metadata: CurrentMetadata,
        attachment: DocumentAttachment | None = None,
        document_id: int | None = None,
    ) -> AgentCategorizationResult:
        state = self.new_state(
            ocr_content, available_options, current_metadata, attachment, document_id
        )
        try:
            for stage in STAGES:
                self.run_stage(stage, state)
            output = self.finish(state)
        except (OmlxError, ValidationError, ValueError) as exc:
            return AgentCategorizationResult(
                error=str(exc), usage_metadata=self._usage(state.stats)
            )
        return AgentCategorizationResult(output=output, usage_metadata=self._usage(state.stats))

    # ------------------------------------------------------------------ staged API
    # Each stage reads and writes a DocumentState, so callers can run one stage across many
    # documents before the next (one model loaded at a time), e.g. for batch evaluation.

    def new_state(
        self,
        ocr_content: str,
        options: AvailableOptions,
        current: CurrentMetadata,
        attachment: DocumentAttachment | None = None,
        document_id: int | None = None,
    ) -> DocumentState:
        return DocumentState(
            ocr=ocr_content or "",
            options=options,
            current=current,
            attachment=attachment,
            document_id=document_id,
            pages=_LazyPages(self.render_pages, attachment),
            filename=attachment.filename if attachment else current.title,
        )

    def stage_model(self, stage: str) -> str | None:
        """The model a stage uses with the current config (None: stage does no model call)."""
        c = self.config
        return {
            "content": c.vision_model,
            "examples": None,
            "extract": c.extract_model,
            "classify": c.chat_model,
            "date": c.date_model,
            "decide": c.decision_model,
        }[stage]

    def run_stage(self, stage: str, state: DocumentState) -> None:
        getattr(self, f"stage_{stage}")(state)

    def stage_content(self, state: DocumentState) -> None:
        content, vision_text = self._content(state.ocr, state.attachment, state.pages, state.stats)
        if not content.strip():
            raise ValueError("Document has no OCR text and no readable attachment")
        state.content = content
        state.vision_text = vision_text
        state.text = _truncate(content, self.config.max_content_chars)

    def stage_examples(self, state: DocumentState) -> None:
        state.examples = []
        if self.example_provider is not None and self.config.examples:
            state.examples = self.example_provider.examples(
                state.document_id, state.filename, state.content, self.config.examples
            )

    def stage_extract(self, state: DocumentState) -> None:
        state.facts = self.client.chat_json(
            self.config.extract_model,
            build_extract_prompt(filename=state.filename, content=state.text),
            extract_schema(),
            stats=state.stats,
        )

    def stage_classify(self, state: DocumentState) -> None:
        proposal = self._classify(
            state.options, state.current, state.text, state.facts, state.examples, state.stats
        )
        if proposal["new_correspondent_name"]:
            matched = self._confirm_new_correspondent(
                proposal["new_correspondent_name"],
                state.facts,
                state.examples,
                state.options,
                state.stats,
            )
            if matched is not None:
                proposal["correspondent_id"] = matched
                proposal["new_correspondent_name"] = None
        state.proposal = proposal

    def stage_date(self, state: DocumentState) -> None:
        if self.config.date_model:
            state.date = self._date(state.filename, state.text, state.pages, state.stats)
            state.date_set = True

    def stage_decide(self, state: DocumentState) -> None:
        options = state.options
        if self.config.decision_model and (options.document_types or options.tags):
            state.decision = self._decide(
                state.filename, state.facts, state.text, state.examples, options, state.stats
            )

    def finish(self, state: DocumentState) -> CategorizationAgentOutput:
        proposal = dict(state.proposal)
        if state.date_set:
            proposal["document_date"] = state.date
        if state.decision is not None:
            proposal["document_type_id"], proposal["tag_ids"] = state.decision[:2]
            if len(state.decision) > 2:
                proposal["storage_path_id"] = state.decision[2]
        output = CategorizationAgentOutput.model_validate(
            {
                **proposal,
                # Only return content when Paperless had no usable OCR of its own.
                "content": state.vision_text
                if state.vision_text and not state.ocr.strip()
                else None,
            }
        )
        return validate_agent_output(output, state.options)

    # ------------------------------------------------------------------ stage internals

    def _content(
        self,
        ocr: str,
        attachment: DocumentAttachment | None,
        pages: _LazyPages,
        stats: CallStats,
    ) -> tuple[str, str | None]:
        needs_vision = attachment is not None and (
            len(ocr.strip()) < self.config.min_ocr_chars
            or attachment.mime_type.startswith("image/")
        )
        if not needs_vision or not self.config.vision_model or self.render_pages is None:
            return ocr, None
        rendered = pages.get()[:MAX_VISION_PAGES]
        if not rendered:
            return ocr, None
        parts: list[dict[str, Any]] = [{"type": "text", "text": VISION_PROMPT}]
        parts += [_image_part(png) for png in rendered]
        vision_text = self.client.chat_text(
            self.config.vision_model,
            parts,
            stats=stats,
            max_tokens=1500,
            temperature=0,
            chat_template_kwargs={"enable_thinking": False},
        )
        if ocr.strip():
            return f"{vision_text}\n\n[Paperless OCR]\n{ocr}", vision_text
        return vision_text, vision_text

    def _sampling(self) -> dict[str, Any]:
        c = self.config
        values = {
            "temperature": c.temperature,
            "top_p": c.top_p,
            "top_k": c.top_k,
            "presence_penalty": c.presence_penalty,
            "thinking_budget": c.thinking_budget if c.thinking else None,
        }
        return {k: v for k, v in values.items() if v is not None}

    def _classify(self, options, current, text, facts, examples, stats) -> dict[str, Any]:
        prompt = build_classify_prompt(
            options=options, current=current, content=text, facts=facts, examples=examples
        )
        max_tokens = 1500 + ((self.config.thinking_budget or 6000) if self.config.thinking else 0)
        samples = self.config.classify_samples
        sampling = self._sampling()
        if samples > 1:
            sampling.setdefault("temperature", self.config.classify_temperature)
        proposals: list[dict[str, Any]] = []
        last_error: Exception | None = None
        attempts = 0
        while len(proposals) < samples and attempts < samples + self.max_retries - 1:
            attempts += 1
            try:
                answer = self.client.chat_json(
                    self.config.chat_model,
                    prompt,
                    classify_schema(options),
                    thinking=self.config.thinking,
                    max_tokens=max_tokens,
                    sampling=sampling,
                    stats=stats,
                )
                proposals.append(self._names_to_ids(answer, options))
            except OmlxError as exc:
                last_error = exc
        if not proposals:
            raise OmlxError(f"Classification failed: {last_error}")
        return vote_proposals(proposals)

    @staticmethod
    def _names_to_ids(answer: dict[str, Any], options: AvailableOptions) -> dict[str, Any]:
        types = {o.name: o.id for o in options.document_types}
        tags = {o.name: o.id for o in options.tags}
        paths = {o.name: o.id for o in options.storage_paths}
        correspondent = (answer.get("correspondent") or "").strip() or None
        correspondent_id = match_correspondent(correspondent, options)
        new_name = None if correspondent_id is not None else correspondent
        if new_name and new_name.lower() in options.correspondent_names_lower():
            new_name = None
        return {
            "title": (answer.get("title") or "").strip() or "Untitled document",
            "document_date": coerce_date(answer.get("document_date")),
            "document_type_id": types.get(answer.get("document_type")),
            "tag_ids": sorted({tags[t] for t in answer.get("tags") or [] if t in tags}),
            "correspondent_id": correspondent_id,
            "new_correspondent_name": new_name,
            "storage_path_id": paths.get(answer.get("storage_path")),
        }

    def _date(
        self,
        filename: str,
        text: str,
        pages: _LazyPages,
        stats: CallStats,
    ) -> date | None:
        prompt = build_date_prompt(filename=filename, content=text)
        content: str | list[dict[str, Any]] = prompt
        first = pages.get()[:1] if self.config.date_vision else []
        if first:
            content = [{"type": "text", "text": prompt}, *map(_image_part, first)]
        answer = self.client.chat_json(
            self.config.date_model, content, date_schema(), max_tokens=300, stats=stats
        )
        return coerce_date(answer.get("document_date"))

    def _confirm_new_correspondent(
        self,
        name: str,
        facts: dict[str, Any],
        examples: list[dict],
        options: AvailableOptions,
        stats: CallStats,
    ) -> int | None:
        """Ask whether a proposed new correspondent is really an existing one (e.g. an
        abbreviation vs the full name, a brand vs its legal entity)."""
        candidates = correspondent_candidates(name, examples, options)
        if not candidates:
            return None
        names = [c.name for c in candidates]
        answer = self.client.chat_json(
            self.config.chat_model,
            build_correspondent_check_prompt(name=name, issuer=facts.get("issuer"), names=names),
            correspondent_check_schema(names),
            stats=stats,
        )
        match = answer.get("match")
        return next((c.id for c in candidates if c.name == match), None)

    def _decide(self, filename, facts, text, examples, options, stats):
        state = build_decision_state(
            filename=filename, facts=facts, content=text, examples=examples
        )
        questions = decision_questions(options)
        if self.config.decide_storage_path and options.storage_paths:
            questions.insert(0, storage_path_question(options))
        answers = self.client.decisions(self.config.decision_model, state, questions, stats=stats)
        type_id = None
        type_answer = answers.get("document_type")
        if type_answer and type_answer.get("choice") != NONE_CHOICE:
            type_id = {o.name: o.id for o in options.document_types}.get(type_answer["choice"])
        tag_ids = sorted(
            tag.id
            for tag in options.tags
            if (answers.get(f"tag:{tag.id}") or {}).get("probability", 0)
            >= self.config.tag_threshold
        )
        if not self.config.decide_storage_path:
            return type_id, tag_ids
        path_answer = answers.get("storage_path") or {}
        path_id = {o.name: o.id for o in options.storage_paths}.get(path_answer.get("choice"))
        return type_id, tag_ids, path_id

    def _usage(self, stats: CallStats) -> AgentUsageMetadata:
        return AgentUsageMetadata(
            provider="omlx",
            model="+".join(stats.models) or self.config.chat_model,
            input_tokens=stats.input_tokens,
            output_tokens=stats.output_tokens,
            total_tokens=stats.input_tokens + stats.output_tokens,
            duration_ms=int(stats.seconds * 1000),
            num_turns=stats.calls,
            extra={"reasoning_tokens": str(stats.reasoning_tokens)},
        )
