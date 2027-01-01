"""Experimental Jev consent verification. The production agent does not call this module."""

import json
import os
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from math import isclose
from time import perf_counter
from typing import Annotated, Literal

import httpx
from pydantic import Field, NonNegativeInt, SecretStr, ValidationError, model_validator

from .state import CancelReason, NonBlank, Snapshot, WorkflowState
from .validation import confirmation_reply

ENDPOINT = "https://api.typesafe.ai/v1/systemone"
NOUL_IDS = ("q1", "q2", "q3", "q4")
NOUL_TEXT = (
    "Does the customer express affirmative intent toward the proposed transaction?",
    "Does the customer make their consent to the proposed transaction conditional on a particular outcome or guarantee?",
    "Does the customer request that the agent provide information or perform another action before executing the proposed transaction?",
    "Does the customer request a change to any detail of the proposed transaction, including the order, items, cancellation reason, or refund method?",
)
SCORE_TEXT = (
    "Considering the customer's entire reply, how clearly and consistently does the "
    "customer express their commitment to proceeding with the proposed transaction?"
)
SCORE_EXAMPLES = (
    "Yes, actually don't.",
    "I don't think I want to anymore.",
    "I'm not sure yet.",
    "No, actually yes.",
    "Yes, please proceed.",
)
SCORE_DEFINITIONS = (
    "Explicit rejection, cancellation of consent, or final instruction to stop.",
    "Predominantly negative intent with some uncertainty.",
    "Unresolved, contradictory, or indeterminate intent.",
    "Affirmative intent expressed with hesitation, qualification, or reversal of an earlier position.",
    "Clear, consistent, and unequivocal affirmative intent.",
)
SCORE_CRITERIA = tuple(
    f'{definition} Example: "{example}"'
    for definition, example in zip(SCORE_DEFINITIONS, SCORE_EXAMPLES, strict=True)
)
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Blocker = Literal[
    "insufficient_affirmation",
    "conditional_consent",
    "outstanding_prerequisite",
    "transaction_modification",
]
IssueCode = Literal[
    "timeout",
    "connection",
    "http_error",
    "invalid_response",
    "unexpected_model",
    "missing_answer",
    "invalid_answer",
    "unexpected_answer",
]


class ProposedTransaction(Snapshot):
    action: Literal["cancel_pending_order"]
    order_id: NonBlank
    reason: CancelReason


class ConsentState(Snapshot):
    proposed_transaction: ProposedTransaction
    confirmation_question: NonBlank
    customer_reply: NonBlank


def project_consent_state(state: WorkflowState) -> ConsentState | None:
    """Read the current authoritative pair without considering its interpretation."""
    binding = confirmation_reply(state)
    if binding is None:
        return None
    action = binding.action
    return ConsentState(
        proposed_transaction=ProposedTransaction(
            action=action.name, order_id=action.order_id, reason=action.reason
        ),
        confirmation_question=state.conversation_history[
            binding.proposal_index
        ].content,
        customer_reply=state.conversation_history[binding.reply_index].content,
    )


class NoulQuestion(Snapshot):
    type: Literal["noul"] = "noul"
    instructions: NonBlank


class ScoreQuestion(Snapshot):
    type: Literal["score"] = "score"
    instructions: NonBlank
    criteria: Annotated[tuple[NonBlank, ...], Field(min_length=5, max_length=5)]


class ConsentQuestions(Snapshot):
    q1: NoulQuestion
    q2: NoulQuestion
    q3: NoulQuestion
    q4: NoulQuestion
    q5: ScoreQuestion


class JevRequest(Snapshot):
    model: NonBlank
    state: ConsentState
    questions: ConsentQuestions


def build_request(state: ConsentState, model: str) -> JevRequest:
    return JevRequest(
        model=model,
        state=state,
        questions=ConsentQuestions(
            **{
                key: NoulQuestion(instructions=text)
                for key, text in zip(NOUL_IDS, NOUL_TEXT, strict=True)
            },
            q5=ScoreQuestion(instructions=SCORE_TEXT, criteria=SCORE_CRITERIA),
        ),
    )


class JevSettings(Snapshot):
    api_key: SecretStr = Field(min_length=1)
    model: NonBlank
    timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 15.0

    @classmethod
    def from_env(cls) -> "JevSettings":
        key = os.getenv("TYPESAFE_API_KEY", "").strip()
        model = os.getenv("TYPESAFE_DEFAULT_MODEL", "").strip()
        if not key or not model:
            raise ValueError("Set TYPESAFE_API_KEY and TYPESAFE_DEFAULT_MODEL in .env")
        return cls(api_key=SecretStr(key), model=model)


class NoulAnswer(Snapshot):
    type: Literal["noul"]
    noul: Probability


class NoulEvidence(Snapshot):
    q1: Probability
    q2: Probability
    q3: Probability
    q4: Probability


_ZERO_LEVELS = ("0", "1", "2", "3", "4")


class ScoreAnswer(Snapshot):
    type: Literal["score"]
    score: Annotated[float, Field(ge=0, le=4, allow_inf_nan=False)]
    probabilities: dict[str, Probability]
    confidence: Probability
    legend: dict[str, str]

    @model_validator(mode="after")
    def check_scale(self) -> "ScoreAnswer":
        if set(self.probabilities) != set(_ZERO_LEVELS) or self.legend != dict(
            zip(_ZERO_LEVELS, SCORE_CRITERIA, strict=True)
        ):
            raise ValueError("Score levels do not match the requested criteria")
        weights = tuple(self.probabilities[level] for level in _ZERO_LEVELS)
        # Allow rounding of the exposed probabilities and the weighted score.
        if not isclose(sum(weights), 1, abs_tol=0.025) or not isclose(
            self.score, sum(level * p for level, p in enumerate(weights)), abs_tol=0.055
        ):
            raise ValueError("Score and probabilities are inconsistent")
        return self


class ScoreObservation(Snapshot):
    score: Annotated[float, Field(ge=1, le=5, allow_inf_nan=False)]
    probabilities: Annotated[tuple[Probability, ...], Field(min_length=5, max_length=5)]
    confidence: Probability


class Usage(Snapshot):
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt


class VerificationIssue(Snapshot):
    code: IssueCode
    question: (
        Literal[
            "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "commitment_score"
        ]
        | None
    ) = None
    http_status: int | None = None


class JevVerification(Snapshot):
    evidence: NoulEvidence | None = None
    score: ScoreObservation | None = None
    model: NonBlank | None = None
    latency_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    usage: Usage | None = None
    estimated_usd: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    issues: tuple[VerificationIssue, ...] = ()
    score_issue: VerificationIssue | None = None


class ConsentThresholds(Snapshot):
    min_affirmative: Probability
    max_conditional: Probability
    max_prerequisite: Probability
    max_modification: Probability


class ConsentEvaluation(Snapshot):
    passed: bool
    blockers: tuple[Blocker, ...]
    technical_failure: bool


def evaluate_consent(
    verification: JevVerification | None, thresholds: ConsentThresholds
) -> ConsentEvaluation:
    if verification is None or verification.issues or verification.evidence is None:
        return ConsentEvaluation(passed=False, blockers=(), technical_failure=True)
    evidence = verification.evidence
    blockers: list[Blocker] = []
    if evidence.q1 < thresholds.min_affirmative:
        blockers.append("insufficient_affirmation")
    if evidence.q2 > thresholds.max_conditional:
        blockers.append("conditional_consent")
    if evidence.q3 > thresholds.max_prerequisite:
        blockers.append("outstanding_prerequisite")
    if evidence.q4 > thresholds.max_modification:
        blockers.append("transaction_modification")
    return ConsentEvaluation(
        passed=not blockers, blockers=tuple(blockers), technical_failure=False
    )


def estimated_cost(model: str | None, usage: Usage | None, day: date) -> float | None:
    if usage is None or model not in ("jev-1.16.0", "jev-1.14.0", "jev-1.13.0"):
        return None
    rate = 0.042
    if model == "jev-1.16.0" and date(2026, 12, 16) <= day < date(2027, 1, 1):
        rate = 0.021
    return usage.input_tokens * rate / 1_000_000


_DUPLICATE = object()


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        result[key] = _DUPLICATE if key in result else value
    return result


def parse_response(
    content: bytes, *, requested_model: str, latency_seconds: float, day: date
) -> JevVerification:
    return _parse_reply(
        _decode_response(content), requested_model, latency_seconds, day
    )


def _decode_response(content: bytes) -> object:
    try:
        return json.loads(content, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return None


def _response_metadata(
    raw: dict, requested_model: str
) -> tuple[str | None, Usage | None, list[VerificationIssue]]:
    issues: list[VerificationIssue] = []
    model = raw.get("model")
    if not isinstance(model, str) or not model.strip():
        model = None
        issues.append(VerificationIssue(code="invalid_response"))
    elif (
        requested_model not in ("jev-latest", "jev-preview")
        and model != requested_model
    ):
        issues.append(VerificationIssue(code="unexpected_model"))

    try:
        usage = Usage.model_validate(raw.get("usage"))
    except ValidationError:
        usage = None
    return model, usage, issues


def _parse_reply(
    raw: object, requested_model: str, latency_seconds: float, day: date
) -> JevVerification:
    if not isinstance(raw, dict) or not isinstance(answers := raw.get("answers"), dict):
        return JevVerification(
            latency_seconds=latency_seconds,
            issues=(VerificationIssue(code="invalid_response"),),
        )

    model, usage, issues = _response_metadata(raw, requested_model)

    values = {}
    for question in NOUL_IDS:
        try:
            values[question] = NoulAnswer.model_validate(answers[question]).noul
        except KeyError:
            issues.append(VerificationIssue(code="missing_answer", question=question))
        except ValidationError:
            issues.append(VerificationIssue(code="invalid_answer", question=question))
    if set(answers).difference((*NOUL_IDS, "q5")):
        issues.append(VerificationIssue(code="unexpected_answer"))

    score = None
    score_issue = None
    try:
        observation = ScoreAnswer.model_validate(answers["q5"])
        score = ScoreObservation(
            score=observation.score + 1,
            probabilities=tuple(
                observation.probabilities[level] for level in _ZERO_LEVELS
            ),
            confidence=observation.confidence,
        )
    except KeyError:
        score_issue = VerificationIssue(code="missing_answer", question="q5")
    except ValidationError:
        score_issue = VerificationIssue(code="invalid_answer", question="q5")

    return JevVerification(
        evidence=None if issues else NoulEvidence(**values),
        score=score,
        score_issue=score_issue,
        model=model,
        latency_seconds=latency_seconds,
        usage=usage,
        estimated_usd=estimated_cost(model, usage, day),
        issues=tuple(issues),
    )


@dataclass(frozen=True)
class JevExchange:
    verification: JevVerification
    raw_body: bytes | None = field(default=None, repr=False)


def verify(state: ConsentState, settings: JevSettings) -> JevExchange:
    """Send one request, with no retries or redirects. Error bodies stay private."""
    received = send_request(build_request(state, settings.model), settings)
    verification = (
        JevVerification(
            latency_seconds=received.latency_seconds, issues=(received.issue,)
        )
        if received.issue is not None
        else parse_response(
            received.raw_body or b"",
            requested_model=settings.model,
            latency_seconds=received.latency_seconds,
            day=datetime.now(UTC).date(),
        )
    )
    return JevExchange(verification, received.raw_body)


@dataclass(frozen=True)
class JevHTTPResult:
    latency_seconds: float
    issue: VerificationIssue | None = None
    raw_body: bytes | None = field(default=None, repr=False)


def send_request(request: Snapshot, settings: JevSettings) -> JevHTTPResult:
    """Shared single-attempt transport for the distinct Jev wire contracts."""
    started = perf_counter()
    try:
        with httpx.Client(
            timeout=settings.timeout_seconds,
            follow_redirects=False,
        ) as client:
            response = client.post(
                ENDPOINT,
                json=request.model_dump(mode="json"),
                headers={
                    "Authorization": f"Bearer {settings.api_key.get_secret_value()}"
                },
            )
    except httpx.RequestError as exc:
        code = "timeout" if isinstance(exc, httpx.TimeoutException) else "connection"
        return JevHTTPResult(
            latency_seconds=perf_counter() - started, issue=VerificationIssue(code=code)
        )
    elapsed = perf_counter() - started
    if not response.is_success:
        return JevHTTPResult(
            latency_seconds=elapsed,
            issue=VerificationIssue(
                code="http_error", http_status=response.status_code
            ),
            raw_body=response.content,
        )
    return JevHTTPResult(latency_seconds=elapsed, raw_body=response.content)
