"""A small OpenAI-compatible chat client with retries, usage, and cost accounting."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

import httpx
from langsmith import traceable

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openai/gpt-4o-mini"
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """The code is safe to show to users. Provider messages are never included."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class LLMSettings:
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    call_timeout: float = 30.0
    request_deadline: float = 55.0
    max_calls: int = 14
    max_tool_calls: int = 10
    max_attempts: int = 2
    max_output_tokens: int = 1200
    retries: int = 2
    reasoning: bool = True  # False asks OpenRouter to skip hidden reasoning tokens

    def __post_init__(self):
        if not self.api_key.strip():
            raise ValueError("An API key is required for the LLM agent")
        if not self.base_url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            raise ValueError("RAG_LLM_BASE_URL must use HTTPS")

    @classmethod
    def from_env(cls) -> LLMSettings | None:
        """Return None when no key is configured, so offline use keeps working."""
        key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not key:
            return None
        deadline = float(os.getenv("RAG_LLM_DEADLINE", "55"))
        return cls(
            api_key=key,
            request_deadline=deadline, call_timeout=max(30.0, deadline / 3),
            model=os.getenv("RAG_LLM_MODEL", DEFAULT_MODEL).strip(),
            base_url=os.getenv("RAG_LLM_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/"),
            reasoning=os.getenv("RAG_LLM_REASONING", "on").strip().lower() != "off",
        )


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_reported: bool = False

    def add(self, raw: dict) -> None:
        self.input_tokens += int(raw.get("prompt_tokens") or 0)
        self.output_tokens += int(raw.get("completion_tokens") or 0)
        if isinstance(raw.get("cost"), (int, float)):
            self.cost_usd += raw["cost"]
            self.cost_reported = True


@dataclass
class Budget:
    """Limits shared by every LLM call made for one question."""
    max_calls: int
    deadline: float
    usage: Usage = field(default_factory=Usage)

    def remaining(self) -> float:
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise LLMError("deadline")
        return left

    def reserve(self) -> None:
        self.remaining()
        if self.usage.calls >= self.max_calls:
            raise LLMError("call_budget")
        self.usage.calls += 1


class ChatClient:
    def __init__(self, settings: LLMSettings, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self._http = httpx.Client(
            transport=transport,
            headers={"Authorization": f"Bearer {settings.api_key}",
                     "X-Title": "Self-Healing Agentic RAG"},
        )

    def new_budget(self, deadline: float | None = None) -> Budget:
        limit = time.monotonic() + self.settings.request_deadline
        return Budget(self.settings.max_calls, min(limit, deadline) if deadline else limit)

    def chat(self, messages: list[dict], budget: Budget, *, tools: list[dict] | None = None,
             tool_choice: str = "auto", json_mode: bool = False) -> dict:
        body = {"model": self.settings.model, "messages": messages, "temperature": 0,
                "max_tokens": self.settings.max_output_tokens}
        if not self.settings.reasoning:
            body["reasoning"] = {"enabled": False, "effort": "none"}  # Ollama reads effort
        if tools:
            body.update(tools=tools, tool_choice=tool_choice)
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        return self._dispatch(body, budget)

    def _dispatch(self, body: dict, budget: Budget) -> dict:
        # LangSmith records this call only when the operator sets LANGSMITH_TRACING=true.
        @traceable(run_type="llm", name="chat_completion")
        def completion(messages: list[dict], model: str) -> dict:
            return self._send(body, budget)

        return completion(body["messages"], body["model"])

    def _send(self, body: dict, budget: Budget) -> dict:
        for attempt in range(self.settings.retries + 1):
            budget.reserve()
            code = "provider_unavailable"
            delay = 0.5 * 2 ** attempt
            try:
                response = self._http.post(
                    self.settings.base_url + "/chat/completions", json=body,
                    timeout=min(self.settings.call_timeout, budget.remaining()),
                )
            except httpx.TimeoutException:
                code = "provider_timeout"
            except httpx.TransportError:
                pass
            else:
                if response.status_code == 200:
                    return self._message(response, budget)
                if response.status_code in (401, 403):
                    raise LLMError("provider_auth")
                if response.status_code == 402:
                    raise LLMError("provider_credit")
                if response.status_code not in _RETRY_STATUS:
                    raise LLMError("provider_rejected")
                if response.status_code == 429:
                    code = "provider_rate_limit"
                    try:
                        delay = max(delay, float(response.headers.get("retry-after", 0)))
                    except ValueError:
                        pass
            if attempt == self.settings.retries or delay >= budget.remaining():
                raise LLMError(code)
            time.sleep(delay)
        raise AssertionError("unreachable")

    @staticmethod
    def _message(response: httpx.Response, budget: Budget) -> dict:
        try:
            payload = response.json()
            budget.usage.add(payload.get("usage") or {})
            message = payload["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise LLMError("provider_invalid_response") from None
        if not isinstance(message, dict):
            raise LLMError("provider_invalid_response")
        return message

    def chat_json(self, messages: list[dict], budget: Budget, check):
        """Parse and validate a JSON reply. Show the model its error once before giving up."""
        for attempt in range(2):
            text = self.chat(messages, budget, json_mode=True).get("content") or ""
            try:
                return check(parse_json(text))
            except (ValueError, KeyError, TypeError) as exc:
                if attempt:
                    raise LLMError("invalid_model_output") from None
                messages = [*messages, {"role": "assistant", "content": text[:4000]},
                            {"role": "user", "content": f"That reply was invalid: {exc}. "
                                                        "Return only the corrected JSON object."}]
        raise AssertionError("unreachable")


def parse_json(text: str) -> dict:
    fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, re.S)
    value = json.loads(fenced.group(1) if fenced else text)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value
