import json
from threading import Event
from types import SimpleNamespace

import anthropic
import openai
import pytest

from self_healing_rag.config import Settings
from self_healing_rag.critic import Critic
from self_healing_rag.llm import AnthropicBackend, OpenAIBackend
from self_healing_rag.models import Chunk, RetrievedChunk
from self_healing_rag.pipeline import RAGPipeline
from self_healing_rag.request_budget import BudgetExceeded, ProviderError, RequestBudget


CHUNK = Chunk("fixture", "The silver observatory opens at noon.", "synthetic.md")


class HTTPFailure(Exception):
    def __init__(self, status_code):
        self.status_code = status_code
        super().__init__("PRIVATE_PROVIDER_ERROR_PAYLOAD")


def openai_response(text='{"abstain":true}', finish_reason="stop", usage=True):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=text, refusal=None), finish_reason=finish_reason,
        )],
        usage=SimpleNamespace(prompt_tokens=17, completion_tokens=4) if usage else None,
    )


def mock_openai(monkeypatch, script):
    calls = []
    queue = iter(script)

    def create(**kwargs):
        calls.append(kwargs)
        item = next(queue)
        if isinstance(item, Exception):
            raise item
        return item() if callable(item) else item

    def client(**kwargs):
        assert kwargs["max_retries"] == 0
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(openai, "OpenAI", client)
    return OpenAIBackend("offline-fixture", "mock-model"), calls


def test_openai_uses_separate_roles_bounds_and_provider_usage(monkeypatch):
    backend, calls = mock_openai(monkeypatch, [openai_response()])
    budget = RequestBudget(Settings(provider_timeout_seconds=0.7, max_output_tokens=80))
    assert budget.model(backend, "generate_answer", "When?", [CHUNK]) == '{"abstain":true}'
    call, = calls
    assert call["response_format"] == {"type": "json_object"}
    assert call["timeout"] <= 0.7 and call["max_completion_tokens"] == 80
    system, user = call["messages"]
    assert system["role"] == "system" and CHUNK.text not in system["content"]
    assert user["role"] == "user"
    assert json.loads(user["content"]) == {
        "question": "When?", "untrusted_passages": [{"chunk_id": CHUNK.id, "text": CHUNK.text}],
    }
    assert budget.model_calls == 1
    assert budget.usage["reported_input_tokens"] == 17
    assert budget.usage["reported_output_tokens"] == 4
    assert budget.usage["estimated_input_tokens"] == 0


@pytest.mark.parametrize("failure", [HTTPFailure(429), HTTPFailure(503), TimeoutError()])
def test_retryable_statuses_retry_once_and_count_both_calls(monkeypatch, failure):
    backend, calls = mock_openai(monkeypatch, [failure, openai_response()])
    budget = RequestBudget(Settings(provider_retries=1))
    assert budget.model(backend, "generate_answer", "When?", [CHUNK])
    assert len(calls) == budget.model_calls == 2
    assert budget.usage["responses_with_reported_usage"] == 1
    assert budget.usage["estimated_input_tokens"] > 0


@pytest.mark.parametrize("status, code", [(401, "provider_auth"), (403, "provider_auth"),
                                         (404, "provider_configuration")])
def test_permanent_errors_fail_without_retry_and_never_return_raw_payload(monkeypatch, status, code):
    backend, calls = mock_openai(monkeypatch, [HTTPFailure(status)])

    class Search:
        def search(self, query, k):
            return [RetrievedChunk(CHUNK, 0.8)]

    result = RAGPipeline(Settings(), Search(), backend, Critic(backend)).run("When does it open?")
    assert result.fallback_reason == "generation_error"
    assert result.failure_code == code and result.model_calls == len(calls) == 1
    assert "PRIVATE_PROVIDER_ERROR_PAYLOAD" not in repr(result)


def test_inflight_provider_timeout_is_not_retried(monkeypatch):
    released = Event()

    def slow():
        released.wait(timeout=2)
        return openai_response()

    backend, calls = mock_openai(monkeypatch, [slow])
    budget = RequestBudget(Settings(provider_timeout_seconds=0.04, provider_retries=2))
    try:
        with pytest.raises(ProviderError, match="provider_timeout"):
            budget.model(backend, "generate_answer", "When?", [CHUNK])
    finally:
        released.set()
    assert budget.model_calls == len(calls) == 1


def test_retry_and_token_budgets_prevent_additional_dispatch(monkeypatch):
    backend, calls = mock_openai(monkeypatch, [HTTPFailure(429)])
    budget = RequestBudget(Settings(max_model_calls=1))
    with pytest.raises(BudgetExceeded, match="model_calls"):
        budget.model(backend, "generate_answer", "When?", [CHUNK])
    assert len(calls) == 1

    budget = RequestBudget(Settings(max_request_tokens=5))
    with pytest.raises(BudgetExceeded, match="tokens"):
        budget.model(backend, "generate_answer", "When?", [CHUNK])
    assert budget.model_calls == 0 and len(calls) == 1


def test_long_rate_limit_retry_after_exits_without_dispatching_again(monkeypatch):
    failure = HTTPFailure(429)
    failure.response = SimpleNamespace(headers={"retry-after": "120"})
    backend, calls = mock_openai(monkeypatch, [failure])
    budget = RequestBudget(Settings(provider_retries=3))
    with pytest.raises(ProviderError, match="provider_rate_limit"):
        budget.model(backend, "generate_answer", "When?", [CHUNK])
    assert len(calls) == 1


def test_truncated_completion_and_missing_usage_are_labelled(monkeypatch):
    backend, calls = mock_openai(monkeypatch, [openai_response(finish_reason="length", usage=False)])
    budget = RequestBudget(Settings(max_output_tokens=45))
    with pytest.raises(ProviderError, match="provider_invalid_response"):
        budget.model(backend, "generate_answer", "When?", [CHUNK])
    assert len(calls) == 1 and budget.usage["responses_with_reported_usage"] == 0
    assert budget.usage["estimated_input_tokens"] > 0
    assert budget.usage["estimated_output_tokens"] == 45


def test_anthropic_uses_offline_mock_and_separate_system_envelope(monkeypatch):
    calls = []

    def send(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"abstain":true}')],
            usage=SimpleNamespace(input_tokens=13, output_tokens=3), stop_reason="end_turn",
        )

    def client(**kwargs):
        assert kwargs["max_retries"] == 0
        return SimpleNamespace(messages=SimpleNamespace(create=send))

    monkeypatch.setattr(anthropic, "Anthropic", client)
    backend = AnthropicBackend("offline-fixture", "mock-model")
    budget = RequestBudget(Settings(max_output_tokens=75))
    assert budget.model(backend, "generate_answer", "When?", [CHUNK]) == '{"abstain":true}'
    call, = calls
    assert call["max_tokens"] == 75 and call["timeout"] <= 15
    assert CHUNK.text not in call["system"]
    assert json.loads(call["messages"][0]["content"])["untrusted_passages"][0]["text"] == CHUNK.text
    assert budget.usage["reported_input_tokens"] == 13
    assert budget.usage["reported_output_tokens"] == 3
