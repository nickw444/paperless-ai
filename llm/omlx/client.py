"""HTTP client for an oMLX server (OpenAI-compatible chat, decisions and embeddings APIs)."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import requests


class OmlxError(RuntimeError):
    """Raised when the oMLX server returns an error or an unusable response."""


@dataclass
class CallStats:
    """Token and timing totals accumulated across the calls made for one document."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    seconds: float = 0.0
    calls: int = 0
    models: list[str] = field(default_factory=list)

    def add(self, model: str, usage: dict[str, Any] | None, seconds: float) -> None:
        usage = usage or {}
        self.input_tokens += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        self.output_tokens += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        details = usage.get("completion_tokens_details") or {}
        self.reasoning_tokens += int(details.get("reasoning_tokens") or 0)
        self.seconds += seconds
        self.calls += 1
        if model not in self.models:
            self.models.append(model)


def _error_message(response) -> str | None:
    """The error text of a failed response, including errors oMLX returns with status 200."""
    if not response.ok:
        return response.text or f"HTTP {response.status_code}"
    try:
        data = response.json()
    except ValueError:
        return None
    if isinstance(data, dict) and "error" in data and not data.get("choices"):
        error = data["error"]
        return error.get("message", str(error)) if isinstance(error, dict) else str(error)
    return None


def parse_json_answer(text: str) -> dict[str, Any]:
    """Parse a JSON object from a model answer, ignoring reasoning and code fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    if not text.startswith("{") and "{" in text:
        text = text[text.index("{") : text.rindex("}") + 1]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("model answer is not a JSON object")
    return data


class OmlxClient:
    """Minimal client; pass a `requests.Session` (or compatible object) to control transport."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        *,
        timeout: float = 900,
        session: requests.Session | None = None,
        swap_models: bool = False,
        busy_retry_delays: tuple[float, ...] = (2, 5, 10, 20, 30),
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.swap_models = swap_models
        self.busy_retry_delays = busy_retry_delays
        self.sleep = sleep
        self._last_model: str | None = None
        if api_key:
            self.session.headers["Authorization"] = f"Bearer {api_key}"

    def _use(self, model: str) -> None:
        """With swap_models, unload the previously used model before switching to another.

        Lets pipelines whose models don't fit in memory together run one model at a time
        (at the cost of reloading models per document). Assumes one document at a time.
        """
        if self.swap_models and self._last_model and self._last_model != model:
            self.unload(self._last_model)
        self._last_model = model

    def _post(self, path: str, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        start = time.monotonic()
        memory_retried = False
        for delay in (*self.busy_retry_delays, None):
            try:
                response = self.session.post(
                    f"{self.base_url}{path}", json=body, timeout=self.timeout
                )
            except requests.RequestException as exc:
                raise OmlxError(f"oMLX request failed: {exc}") from exc
            error = _error_message(response)
            if error is None:
                return response.json(), time.monotonic() - start
            if delay is None:
                break
            # 409: the model is busy (e.g. an unload is still pending). 507: the model cannot be
            # loaded yet because memory from a just-unloaded model is still being released.
            # "being unloaded": this request was aborted because the model is unloading.
            if response.status_code in (409, 507) or "being unloaded" in error:
                self.sleep(delay)
                continue
            # Memory guard rejection: memory held by the model (caches built up over a long
            # run) can be freed by unloading it; the retry reloads it fresh.
            if "memory guard" in error and body.get("model") and not memory_retried:
                memory_retried = True
                self.unload(body["model"])
                self.sleep(delay)
                continue
            break
        raise OmlxError(f"oMLX {path} returned {response.status_code}: {response.text[:500]}")

    def chat_text(
        self,
        model: str,
        content: str | list[dict[str, Any]],
        *,
        stats: CallStats | None = None,
        **params: Any,
    ) -> str:
        """Run one chat completion and return the assistant text (reasoning stripped)."""
        self._use(model)
        body = {"model": model, "messages": [{"role": "user", "content": content}], **params}
        data, elapsed = self._post("/v1/chat/completions", body)
        if stats is not None:
            stats.add(model, data.get("usage"), elapsed)
        try:
            text = data["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError) as exc:
            raise OmlxError(f"Unexpected chat response: {str(data)[:300]}") from exc
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

    def chat_json(
        self,
        model: str,
        content: str | list[dict[str, Any]],
        schema: dict[str, Any],
        *,
        thinking: bool = False,
        max_tokens: int = 1500,
        sampling: dict[str, Any] | None = None,
        stats: CallStats | None = None,
    ) -> dict[str, Any]:
        """Chat completion constrained to (or, when thinking, instructed with) a JSON schema.

        A response_format grammar applies from the first generated token and suppresses
        reasoning, so in thinking mode the schema goes in the prompt and the final answer is
        parsed after the reasoning instead.
        """
        params: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": thinking},
            **(sampling or {}),
        }
        if thinking:
            suffix = (
                "\n\nThink it through, then answer with ONLY a JSON object matching this "
                f"JSON Schema:\n{json.dumps(schema)}"
            )
            if isinstance(content, str):
                content = content + suffix
            else:
                content = [{"type": "text", "text": content[0]["text"] + suffix}, *content[1:]]
        else:
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema, "strict": True},
            }
        text = self.chat_text(model, content, stats=stats, **params)
        try:
            return parse_json_answer(text)
        except (ValueError, json.JSONDecodeError) as exc:
            raise OmlxError(f"Model did not return valid JSON: {text[:300]}") from exc

    def decisions(
        self,
        model: str,
        state: str,
        questions: list[dict[str, Any]],
        *,
        stats: CallStats | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Answer typed questions with option probabilities; returns answers keyed by name."""
        self._use(model)
        data, elapsed = self._post(
            "/v1/decisions", {"model": model, "input": state, "questions": questions}
        )
        if stats is not None:
            stats.add(model, data.get("usage"), elapsed)
        return {answer["name"]: answer for answer in data.get("answers", [])}

    def unload(self, model: str) -> None:
        """Ask the server to unload a model (best effort)."""
        try:
            self.session.post(f"{self.base_url}/v1/models/{model}/unload", timeout=60)
        except requests.RequestException:
            pass

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        data, _ = self._post("/v1/embeddings", {"model": model, "input": texts})
        rows = sorted(data["data"], key=lambda row: row["index"])
        return [row["embedding"] for row in rows]
