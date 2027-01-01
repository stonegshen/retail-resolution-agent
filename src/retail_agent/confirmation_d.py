"""Configuration D's independent semantic observations and Python routing rules."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from math import isclose
from typing import Literal

from pydantic import TypeAdapter, ValidationError, model_validator

from .jev import (
    NOUL_IDS,
    NOUL_TEXT,
    Blocker,
    ConsentState,
    ConsentThresholds,
    JevSettings,
    NoulAnswer,
    NoulQuestion,
    Probability,
    Usage,
    VerificationIssue,
    _decode_response,
    _response_metadata,
    estimated_cost,
    send_request,
)
from .state import NonBlank, Snapshot

MODEL = "jev-1.16.0"
AUTHORIZATION_IDS = (*NOUL_IDS, "q5")
_PROBABILITY = TypeAdapter(Probability)


class AuthorizationThresholds(ConsentThresholds):
    min_object_of_consent: Probability


AUTHORIZATION_THRESHOLDS = AuthorizationThresholds(
    min_affirmative=0.90,
    max_conditional=0.40,
    max_prerequisite=0.40,
    max_modification=0.40,
    min_object_of_consent=0.97,
)
ROUTING_IDS = ("q7", "q8", "q9")
QUESTION_TEXT = {
    "q5": "Is performing the proposed transaction itself the subject of the customer's expressed agreement?",
    "q6": "Considering the entire reply, what is the customer's final expressed position toward proceeding with the proposed transaction?",
    "q7": "Does the customer decline or retract consent to the specific transaction currently proposed?",
    "q8": "Does the customer indicate that they want to discontinue the entire current service request without pursuing further assistance?",
    "q9": "Does the customer introduce a question, correction, condition, or alternative request that requires further investigation before the current interaction can be resolved?",
}
NOUL_CRITERIA = {
    "q5": (
        "The customer expresses agreement with performing the proposed transaction, including agreement subject to conditions.",
        "The customer merely acknowledges information, confirms a factual detail, agrees to a different action, or expresses no agreement.",
    ),
    "q7": (
        "The customer communicates that the proposed transaction should not proceed, including when requesting an alternative action.",
        "The customer expresses uncertainty, requests additional information, or withholds consent pending a condition without declining the transaction.",
    ),
    "q8": (
        "The customer explicitly abandons the broader request or communicates that no further assistance is wanted.",
        "The customer declines a particular transaction, requests a modification, changes objectives, or expresses uncertainty without clearly ending the broader interaction.",
    ),
    "q9": (
        "The customer supplies revised transaction details, changes their objective, requests information, or introduces a condition requiring assessment.",
        "The customer simply approves, declines, expresses uncertainty, or ends the interaction without introducing another actionable matter.",
    ),
}
POSITION_CRITERIA = {
    "affirmative": "The customer ultimately expresses agreement to proceed, potentially subject to conditions.",
    "negative": "The customer ultimately declines or retracts agreement.",
    "undecided": "The customer expresses unresolved hesitation, uncertainty, or conflicting intentions.",
    "unexpressed": "The customer does not communicate a position on proceeding.",
}
REVERSAL_INSTRUCTION = "Earlier statements superseded by an explicit reversal should not determine the customer's final position."
Position = Literal["affirmative", "negative", "undecided", "unexpressed"]


class NoulCriteria(Snapshot):
    true: NonBlank
    false: NonBlank


class CriteriaNoulQuestion(NoulQuestion):
    criteria: NoulCriteria


class PositionQuestion(Snapshot):
    type: Literal["choice"] = "choice"
    instructions: tuple[NonBlank, NonBlank]
    criteria: dict[Position, NonBlank]


class ClassificationQuestions(Snapshot):
    q1: NoulQuestion
    q2: NoulQuestion
    q3: NoulQuestion
    q4: NoulQuestion
    q5: CriteriaNoulQuestion
    q6: PositionQuestion
    q7: CriteriaNoulQuestion
    q8: CriteriaNoulQuestion
    q9: CriteriaNoulQuestion


class ClassificationRequest(Snapshot):
    model: Literal["jev-1.16.0"] = MODEL
    state: ConsentState
    questions: ClassificationQuestions


def build_classification_request(state: ConsentState) -> ClassificationRequest:
    extra = {
        q: CriteriaNoulQuestion(
            instructions=QUESTION_TEXT[q],
            criteria=NoulCriteria(true=positive, false=negative),
        )
        for q, (positive, negative) in NOUL_CRITERIA.items()
    }
    return ClassificationRequest(
        state=state,
        questions=ClassificationQuestions(
            **{
                key: NoulQuestion(instructions=text)
                for key, text in zip(NOUL_IDS, NOUL_TEXT, strict=True)
            },
            **extra,
            q6=PositionQuestion(
                instructions=(QUESTION_TEXT["q6"], REVERSAL_INSTRUCTION),
                criteria=POSITION_CRITERIA.copy(),
            ),
        ),
    )


class PositionAnswer(Snapshot):
    type: Literal["choice"]
    choice: Position
    confidence: Probability
    probabilities: dict[Position, Probability]

    @model_validator(mode="after")
    def check_distribution(self) -> "PositionAnswer":
        if (
            set(self.probabilities) != set(POSITION_CRITERIA)
            or not isclose(sum(self.probabilities.values()), 1, abs_tol=0.02)
            or self.probabilities[self.choice] != max(self.probabilities.values())
        ):
            raise ValueError("Invalid final-position distribution")
        return self


class RoutingSignals(Snapshot):
    q7: Probability | None = None
    q8: Probability | None = None
    q9: Probability | None = None


class AuthorizationEvidence(Snapshot):
    q1: Probability | None = None
    q2: Probability | None = None
    q3: Probability | None = None
    q4: Probability | None = None
    q5: Probability | None = None


class AuthorizationVerification(Snapshot):
    evidence: AuthorizationEvidence = AuthorizationEvidence()
    model: NonBlank | None = None
    latency_seconds: float
    usage: Usage | None = None
    estimated_usd: float | None = None
    issues: tuple[VerificationIssue, ...] = ()


class Classification(Snapshot):
    authorization: AuthorizationVerification
    final_position: PositionAnswer | None = None
    routing_signals: RoutingSignals = RoutingSignals()
    routing_issues: tuple[VerificationIssue, ...] = ()
    observation_issues: tuple[VerificationIssue, ...] = ()


def parse_classification(
    content: bytes, *, latency_seconds: float, day: date
) -> Classification:
    raw = _decode_response(content)
    if not isinstance(raw, dict) or not isinstance(answers := raw.get("answers"), dict):
        return Classification(
            authorization=AuthorizationVerification(
                latency_seconds=latency_seconds,
                issues=(VerificationIssue(code="invalid_response"),),
            )
        )
    model, usage, authorization_issues = _response_metadata(raw, MODEL)
    # Archived ten-question responses can be replayed without reading the Score.
    if set(answers).difference(
        (*AUTHORIZATION_IDS, "q6", *ROUTING_IDS, "commitment_score")
    ):
        authorization_issues.append(VerificationIssue(code="unexpected_answer"))

    def noul(q: str, issues: list[VerificationIssue]) -> float | None:
        try:
            return NoulAnswer.model_validate(answers[q]).noul
        except KeyError:
            issues.append(VerificationIssue(code="missing_answer", question=q))
        except ValidationError:
            issues.append(VerificationIssue(code="invalid_answer", question=q))
        return None

    evidence = AuthorizationEvidence(
        **{q: noul(q, authorization_issues) for q in AUTHORIZATION_IDS}
    )
    routing_issues: list[VerificationIssue] = []
    signals = RoutingSignals(**{q: noul(q, routing_issues) for q in ROUTING_IDS})
    observation_issues: list[VerificationIssue] = []
    final_position = None
    try:
        final_position = PositionAnswer.model_validate(answers["q6"])
    except KeyError:
        observation_issues.append(
            VerificationIssue(code="missing_answer", question="q6")
        )
    except ValidationError:
        observation_issues.append(
            VerificationIssue(code="invalid_answer", question="q6")
        )
    return Classification(
        authorization=AuthorizationVerification(
            evidence=evidence,
            model=model,
            latency_seconds=latency_seconds,
            usage=usage,
            estimated_usd=estimated_cost(model, usage, day),
            issues=tuple(authorization_issues),
        ),
        final_position=final_position,
        routing_signals=signals,
        routing_issues=tuple(routing_issues),
        observation_issues=tuple(observation_issues),
    )


@dataclass(frozen=True)
class ClassificationExchange:
    result: Classification
    raw_body: bytes | None = field(default=None, repr=False)


def classify(state: ConsentState, settings: JevSettings) -> ClassificationExchange:
    if settings.model != MODEL:
        raise ValueError("Configuration D requires jev-1.16.0")
    received = send_request(build_classification_request(state), settings)
    result = (
        Classification(
            authorization=AuthorizationVerification(
                latency_seconds=received.latency_seconds, issues=(received.issue,)
            )
        )
        if received.issue is not None
        else parse_classification(
            received.raw_body or b"",
            latency_seconds=received.latency_seconds,
            day=datetime.now(UTC).date(),
        )
    )
    return ClassificationExchange(result, received.raw_body)


class ConfidenceRegions(Snapshot):
    low: Probability
    high: Probability

    @model_validator(mode="after")
    def ordered(self) -> "ConfidenceRegions":
        if self.low >= self.high:
            raise ValueError("Low cutoff must be below high cutoff")
        return self

    def region(self, value: float | None) -> Literal["low", "high", "uncertain"]:
        if value is not None:
            if value <= self.low:
                return "low"
            if value >= self.high:
                return "high"
        return "uncertain"


class RoutingThresholds(Snapshot):
    q7: ConfidenceRegions
    q8: ConfidenceRegions
    q9: ConfidenceRegions


class NonapprovalRoute(Snapshot):
    destination: Literal["reconfirm", "decline", "investigate", "terminate", "clarify"]
    decline_proposal: bool = False


def route_nonapproval(
    signals: RoutingSignals, thresholds: RoutingThresholds
) -> NonapprovalRoute:
    if signals.q7 is None or signals.q8 is None or signals.q9 is None:
        return NonapprovalRoute(destination="clarify")
    rejection = thresholds.q7.region(signals.q7)
    withdrawal = thresholds.q8.region(signals.q8)
    investigation = thresholds.q9.region(signals.q9)
    if withdrawal == "high" and investigation == "low":
        return NonapprovalRoute(destination="terminate")
    if withdrawal != "low" or "uncertain" in (rejection, investigation):
        return NonapprovalRoute(destination="clarify")
    declined = rejection == "high"
    if investigation == "high":
        return NonapprovalRoute(destination="investigate", decline_proposal=declined)
    if declined:
        return NonapprovalRoute(destination="decline", decline_proposal=True)
    return NonapprovalRoute(destination="reconfirm")


AuthorizationBlocker = Blocker | Literal["insufficient_object_of_consent"]


class AuthorizationEvaluation(Snapshot):
    passed: bool
    blockers: tuple[AuthorizationBlocker, ...]
    technical_failure: bool
    thresholds: AuthorizationThresholds


def evaluate_authorization(
    verification: AuthorizationVerification | None,
    thresholds: AuthorizationThresholds = AUTHORIZATION_THRESHOLDS,
) -> AuthorizationEvaluation:
    evidence = (
        verification.evidence if verification is not None else AuthorizationEvidence()
    )
    conditions: tuple[tuple[float | None, float, bool, AuthorizationBlocker], ...] = (
        (evidence.q1, thresholds.min_affirmative, True, "insufficient_affirmation"),
        (evidence.q2, thresholds.max_conditional, False, "conditional_consent"),
        (evidence.q3, thresholds.max_prerequisite, False, "outstanding_prerequisite"),
        (evidence.q4, thresholds.max_modification, False, "transaction_modification"),
        (
            evidence.q5,
            thresholds.min_object_of_consent,
            True,
            "insufficient_object_of_consent",
        ),
    )
    blockers: list[AuthorizationBlocker] = []
    technical_failure = verification is None or bool(verification.issues)
    for value, cutoff, minimum, reason in conditions:
        try:
            probability = _PROBABILITY.validate_python(value, strict=True)
        except ValidationError:
            technical_failure = True
            continue
        satisfies_cutoff = probability >= cutoff if minimum else probability <= cutoff
        if not satisfies_cutoff:
            blockers.append(reason)
    return AuthorizationEvaluation(
        passed=not technical_failure and not blockers,
        blockers=tuple(blockers),
        technical_failure=technical_failure,
        thresholds=thresholds,
    )


class ClassificationOutcome(Snapshot):
    authorization: AuthorizationEvaluation
    routing: NonapprovalRoute | None = None


def evaluate_classification(
    result: Classification | None,
    routing_thresholds: RoutingThresholds,
    authorization_thresholds: AuthorizationThresholds = AUTHORIZATION_THRESHOLDS,
) -> ClassificationOutcome:
    verdict = evaluate_authorization(
        result.authorization if result else None, authorization_thresholds
    )
    routing = None
    if result is not None and not verdict.passed and not verdict.technical_failure:
        routing = (
            NonapprovalRoute(destination="clarify")
            if result.routing_issues
            else route_nonapproval(result.routing_signals, routing_thresholds)
        )
    return ClassificationOutcome(authorization=verdict, routing=routing)


@dataclass(frozen=True)
class ConfirmationClassifier:
    infer: Callable[[ConsentState], Classification]
    routing_thresholds: RoutingThresholds
    authorization_thresholds: AuthorizationThresholds = AUTHORIZATION_THRESHOLDS
