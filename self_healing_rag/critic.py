from __future__ import annotations

from collections.abc import Callable, Sequence

from .grounding import (
    MAX_CLAIMS,
    AnswerDraft,
    ValidationError,
    citation_ids,
    claim_text,
    json_object,
    parse_draft,
    spans_for,
)
from .llm import LLMBackend
from .models import Chunk, Claim, CriticResult, FALLBACK_ANSWER
from .request_budget import BudgetExceeded, ProviderError
from .telemetry import annotate, span


class Critic:
    def __init__(self, backend: LLMBackend, backend_retries: int = 1) -> None:
        self.backend = backend
        self.backend_retries = max(0, backend_retries)

    def evaluate(
        self, query: str, answer: str, chunks: Sequence[Chunk], *,
        draft: AnswerDraft | None = None, call: Callable[[], str] | None = None,
        limit: int = 16000,
    ) -> CriticResult:
        if answer == FALLBACK_ANSWER:
            return CriticResult(False, status="fallback", reason="model_abstained")
        if not answer.strip():
            return CriticResult(False, error="Empty answer", reason="invalid_output")

        failure_code = "invalid_critic_output"
        parsed = None
        for _ in range(self.backend_retries + 1):
            try:
                raw = call() if call else self.backend.critique_answer(query, answer, chunks)
                payload = json_object(raw, limit)
                parsed = self._parse(payload, limit)
                break
            except BudgetExceeded:
                raise
            except ProviderError as exc:
                failure_code = exc.code
                break  # Bounded transport retries are handled by the request budget.
            except ValidationError as exc:
                failure_code = str(exc)
            except Exception:
                failure_code = "critic_unavailable"
                if call is not None:
                    break
        if parsed is None:
            return self._unavailable(failure_code)
        verdict, checked, rewrite = parsed

        if verdict in {"ambiguous_question", "conflicting_evidence"}:
            return CriticResult(False, reformulated_query=rewrite, reason=verdict)
        if verdict == "ungrounded" or not all(row[1] for row in checked):
            return CriticResult(
                False, [Claim(text, False) for text, _, _ in checked],
                reformulated_query=rewrite, reason="unsupported_claims",
            )
        with span("citation_validation"):
            return self._verify_citations(answer, chunks, draft, limit, checked, rewrite)

    @staticmethod
    def _verify_citations(answer, chunks, draft, limit, checked, rewrite) -> CriticResult:
        try:
            original = draft or parse_draft(answer, limit)
            if len(checked) != len(original.claims):
                raise ValidationError("critic_claim_coverage")
            claims = []
            for candidate, (text, _, ids) in zip(original.claims, checked):
                if text != candidate.text:
                    raise ValidationError("critic_claim_mismatch")
                spans = spans_for(candidate, ids, chunks)
                claims.append(Claim(text, True, list(ids), spans))
        except ValidationError as exc:
            annotate(outcome="fallback", reason="unsupported_claims")
            return CriticResult(
                False, [Claim(text, False) for text, _, _ in checked],
                reformulated_query=rewrite, reason="unsupported_claims",
                validation_errors=(str(exc),),
            )
        annotate(verified_claims=len(claims),
                 citation_count=len({chunk_id for claim in claims for chunk_id in claim.evidence_chunk_ids}))
        return CriticResult(True, claims, status="grounded")

    @staticmethod
    def _unavailable(code: str) -> CriticResult:
        return CriticResult(
            False, error="Claim verification unavailable", status="critic_unavailable",
            reason="critic_error", failure_code=code,
        )

    @staticmethod
    def _parse(payload: dict, limit: int) -> tuple:
        verdict = payload.get("verdict")
        rows = payload.get("claims")
        rewrite = payload.get("reformulated_query", "")
        if (set(payload) - {"verdict", "claims", "reformulated_query"}
                or verdict not in ("grounded", "ungrounded", "ambiguous_question", "conflicting_evidence")
                or not isinstance(rows, list) or len(rows) > MAX_CLAIMS
                or (verdict in ("grounded", "ungrounded") and not rows)
                or not isinstance(rewrite, str)):
            raise ValidationError("invalid_critic_schema")
        checked = []
        for row in rows:
            if (not isinstance(row, dict)
                    or set(row) != {"claim", "supported", "evidence_chunk_ids"}
                    or type(row["supported"]) is not bool):
                raise ValidationError("invalid_critic_claim")
            ids = citation_ids(row["evidence_chunk_ids"])
            if bool(ids) != row["supported"]:
                raise ValidationError("invalid_critic_evidence")
            checked.append((claim_text(row["claim"], limit), row["supported"], ids))
        if len({row[0] for row in checked}) != len(checked):
            raise ValidationError("duplicate_critic_claim")
        return verdict, checked, rewrite
