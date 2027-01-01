"""Verify Configuration D's independent provider contract and deterministic routing."""

import json
from datetime import date
from itertools import product

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from retail_agent.confirmation_d import (
    AUTHORIZATION_THRESHOLDS,
    MODEL,
    AuthorizationThresholds,
    Classification,
    ConfidenceRegions,
    NonapprovalRoute,
    RoutingSignals,
    RoutingThresholds,
    build_classification_request,
    classify,
    evaluate_classification,
    parse_classification,
    route_nonapproval,
)
from retail_agent.jev import (
    ConsentState,
    JevSettings,
    ProposedTransaction,
    build_request,
)

TODAY = date(2026, 12, 29)
REGIONS = ConfidenceRegions(low=0.2, high=0.8)
ROUTING = RoutingThresholds(q7=REGIONS, q8=REGIONS, q9=REGIONS)
STATE = ConsentState(
    proposed_transaction=ProposedTransaction(
        action="cancel_pending_order", order_id="#12345", reason="ordered by mistake"
    ),
    confirmation_question="Would you like me to cancel the order?",
    customer_reply="Yes, please cancel it.",
)
EXPECTED_QUESTIONS = {
    "q5": (
        "Is performing the proposed transaction itself the subject of the customer's expressed agreement?",
        "The customer expresses agreement with performing the proposed transaction, including agreement subject to conditions.",
        "The customer merely acknowledges information, confirms a factual detail, agrees to a different action, or expresses no agreement.",
    ),
    "q7": (
        "Does the customer decline or retract consent to the specific transaction currently proposed?",
        "The customer communicates that the proposed transaction should not proceed, including when requesting an alternative action.",
        "The customer expresses uncertainty, requests additional information, or withholds consent pending a condition without declining the transaction.",
    ),
    "q8": (
        "Does the customer indicate that they want to discontinue the entire current service request without pursuing further assistance?",
        "The customer explicitly abandons the broader request or communicates that no further assistance is wanted.",
        "The customer declines a particular transaction, requests a modification, changes objectives, or expresses uncertainty without clearly ending the broader interaction.",
    ),
    "q9": (
        "Does the customer introduce a question, correction, condition, or alternative request that requires further investigation before the current interaction can be resolved?",
        "The customer supplies revised transaction details, changes their objective, requests information, or introduces a condition requiring assessment.",
        "The customer simply approves, declines, expresses uncertainty, or ends the interaction without introducing another actionable matter.",
    ),
}


def raw_result(*, q1=0.90, q2=0.40, q3=0.40, q4=0.40, q5=0.97, q7=0.1, q8=0.1, q9=0.1):
    probabilities = (q1, q2, q3, q4, q5, q7, q8, q9)
    return {
        "model": MODEL,
        "answers": {
            **{
                f"q{i}": {"type": "noul", "noul": p}
                for i, p in zip((1, 2, 3, 4, 5, 7, 8, 9), probabilities, strict=True)
            },
            "q6": {
                "type": "choice",
                "choice": "negative",
                "confidence": 1.0,
                "probabilities": {
                    "affirmative": 0,
                    "negative": 1,
                    "undecided": 0,
                    "unexpressed": 0,
                },
            },
        },
        "usage": {"input_tokens": 800, "output_tokens": 100},
    }


def parse(raw):
    blob = raw if isinstance(raw, bytes) else json.dumps(raw).encode()
    return parse_classification(blob, latency_seconds=0.2, day=TODAY)


def test_exact_wire_shape_and_all_question_wording():
    body = build_classification_request(STATE).model_dump(mode="json")
    legacy = build_request(STATE, MODEL).model_dump(mode="json")
    assert set(body) == {"model", "state", "questions"}
    assert body["state"] == legacy["state"] == STATE.model_dump(mode="json")
    questions = body["questions"]
    assert list(questions) == [f"q{i}" for i in range(1, 10)]
    assert all(questions[q] == legacy["questions"][q] for q in ("q1", "q2", "q3", "q4"))
    assert legacy["questions"]["q5"]["type"] == "score"
    for q, (wording, positive, negative) in EXPECTED_QUESTIONS.items():
        assert questions[q] == {
            "type": "noul",
            "instructions": wording,
            "criteria": {"true": positive, "false": negative},
        }
    assert questions["q6"] == {
        "type": "choice",
        "instructions": [
            "Considering the entire reply, what is the customer's final expressed position toward proceeding with the proposed transaction?",
            "Earlier statements superseded by an explicit reversal should not determine the customer's final position.",
        ],
        "criteria": {
            "affirmative": "The customer ultimately expresses agreement to proceed, potentially subject to conditions.",
            "negative": "The customer ultimately declines or retracts agreement.",
            "undecided": "The customer expresses unresolved hesitation, uncertainty, or conflicting intentions.",
            "unexpressed": "The customer does not communicate a position on proceeding.",
        },
    }


def test_one_provider_call_and_pinned_model(monkeypatch):
    requests = []

    def send(client, request, **kwargs):
        requests.append(request)
        assert request.url.path == "/v1/systemone"
        assert request.headers["Authorization"] == "Bearer fake-key"
        assert json.loads(request.content) == build_classification_request(
            STATE
        ).model_dump(mode="json")
        return httpx.Response(200, request=request, json=raw_result())

    monkeypatch.setattr(httpx.Client, "send", send)
    result = classify(STATE, JevSettings(api_key=SecretStr("fake-key"), model=MODEL))
    assert len(requests) == 1 and result.raw_body is not None
    assert result.result.authorization.usage.input_tokens == 800
    assert evaluate_classification(result.result, ROUTING).authorization.passed
    with pytest.raises(ValueError, match="requires"):
        classify(STATE, JevSettings(api_key=SecretStr("fake-key"), model="jev-latest"))
    assert len(requests) == 1


GATE_FAILURES = (
    ("q1", 0.899, "insufficient_affirmation"),
    ("q2", 0.401, "conditional_consent"),
    ("q3", 0.401, "outstanding_prerequisite"),
    ("q4", 0.401, "transaction_modification"),
    ("q5", 0.969, "insufficient_object_of_consent"),
)


def test_set_a_inclusive_boundaries_and_configurable_thresholds():
    assert AUTHORIZATION_THRESHOLDS.model_dump() == {
        "min_affirmative": 0.90,
        "max_conditional": 0.4,
        "max_prerequisite": 0.4,
        "max_modification": 0.4,
        "min_object_of_consent": 0.97,
    }
    observed = parse(raw_result(q7=1, q8=1, q9=1))
    assert observed.authorization.evidence.q5 == 0.97
    assert observed.final_position.choice == "negative"
    passed = evaluate_classification(observed, ROUTING)
    assert passed.authorization.passed and passed.routing is None
    assert passed.authorization.thresholds == AUTHORIZATION_THRESHOLDS
    custom = AuthorizationThresholds.model_validate(
        AUTHORIZATION_THRESHOLDS.model_dump() | {"min_object_of_consent": 0.98}
    )
    veto = evaluate_classification(observed, ROUTING, custom)
    assert not veto.authorization.passed
    assert veto.authorization.blockers == ("insufficient_object_of_consent",)
    assert veto.authorization.thresholds == custom


@pytest.mark.parametrize(("signal", "value", "blocker"), GATE_FAILURES)
def test_each_gate_signal_independently_blocks(signal, value, blocker):
    data = raw_result(q9=1, **{signal: value})
    result = evaluate_classification(parse(data), ROUTING)
    assert not result.authorization.passed
    assert not result.authorization.technical_failure
    assert result.authorization.blockers == (blocker,)
    assert result.routing == NonapprovalRoute(destination="investigate")


def test_set_a_records_all_simultaneous_semantic_blockers():
    result = evaluate_classification(
        parse(raw_result(q8=1, **{q: v for q, v, _ in GATE_FAILURES})), ROUTING
    )
    assert not result.authorization.passed
    assert not result.authorization.technical_failure
    assert result.authorization.blockers == tuple(b for _, _, b in GATE_FAILURES)
    assert result.routing.destination == "terminate"


@pytest.mark.parametrize("missing", ("q1", "q2", "q3", "q4", "q5"))
def test_missing_gate_answers_cannot_trigger_autonomous_resolution(missing):
    data = raw_result(q8=1)
    data["answers"].pop(missing)
    observed = parse(data)
    result = evaluate_classification(observed, ROUTING)
    assert not result.authorization.passed
    assert result.authorization.technical_failure and result.routing is None
    assert [(i.code, i.question) for i in observed.authorization.issues] == [
        ("missing_answer", missing)
    ]


@pytest.mark.parametrize("question", ("q1", "q2", "q3", "q4", "q5"))
@pytest.mark.parametrize(
    "value", (True, "0.98", None, float("nan"), float("inf"), -0.1, 1.2)
)
def test_malformed_gate_probabilities_fail_closed(question, value):
    data = raw_result(q8=1, **{question: value})
    observed = parse(data)
    result = evaluate_classification(observed, ROUTING)
    assert not result.authorization.passed
    assert result.authorization.technical_failure and result.routing is None
    assert [(i.code, i.question) for i in observed.authorization.issues] == [
        ("invalid_answer", question)
    ]


def test_invalid_evidence_in_injected_classifier_cannot_enable_routing():
    parsed = parse(raw_result(q8=1))
    invalid = parsed.authorization.evidence.model_copy(update={"q5": float("nan")})
    outcome = evaluate_classification(
        parsed.model_copy(
            update={
                "authorization": parsed.authorization.model_copy(
                    update={"evidence": invalid}
                )
            }
        ),
        ROUTING,
    )
    assert outcome.authorization.technical_failure
    assert not outcome.authorization.passed and outcome.routing is None


def test_partial_evidence_preserves_other_blockers():
    data = raw_result(q1=0.89, q3=0.41, q5=0.96, q8=1)
    del data["answers"]["q2"]
    observed = parse(data)
    result = evaluate_classification(observed, ROUTING)
    assert result.authorization.technical_failure and result.routing is None
    assert result.authorization.blockers == (
        "insufficient_affirmation",
        "outstanding_prerequisite",
        "insufficient_object_of_consent",
    )


@pytest.mark.parametrize("q5", (0.97, 0.96))
def test_observational_faults_are_isolated(q5):
    data = raw_result(q5=q5)
    original = parse(data)
    assert original.final_position.model_dump() == data["answers"]["q6"]
    data["answers"]["q6"] = {}
    broken = parse(data)
    assert broken.final_position is None
    assert [(i.code, i.question) for i in broken.observation_issues] == [
        ("invalid_answer", "q6")
    ]
    del data["answers"]["q6"]
    missing = parse(data)
    assert missing.final_position is None
    assert [(i.code, i.question) for i in missing.observation_issues] == [
        ("missing_answer", "q6")
    ]
    data["answers"]["q6"] = {
        "type": "choice",
        "choice": "affirmative",
        "confidence": 1.0,
        "probabilities": {
            "affirmative": 1,
            "negative": 0,
            "undecided": 0,
            "unexpressed": 0,
        },
    }
    expected = evaluate_classification(original, ROUTING)
    assert expected.authorization.passed is (q5 == 0.97)
    assert evaluate_classification(parse(data), ROUTING) == expected
    assert evaluate_classification(broken, ROUTING) == expected
    assert evaluate_classification(missing, ROUTING) == expected


def test_historical_score_is_ignored_when_replaying_raw_responses():
    data = raw_result(q5=0.96)
    original = parse(data)
    data["answers"]["commitment_score"] = {"type": "score", "score": 4}
    assert parse(data) == original
    data["answers"]["commitment_score"] = {"malformed": True}
    assert parse(data) == original
    assert "score" not in original.authorization.model_dump()


def test_duplicate_answers_and_wrong_model():
    data = raw_result(q1=0.5, q8=1)
    duplicated = json.dumps(data).replace('"q7":', '"q7": {}, "q7":').encode()
    result = evaluate_classification(parse(duplicated), ROUTING)
    assert (
        not result.authorization.passed and not result.authorization.technical_failure
    )
    assert result.routing == NonapprovalRoute(destination="clarify")
    data["model"] = "jev-1.14.0"
    wrong = evaluate_classification(parse(data), ROUTING)
    assert wrong.authorization.technical_failure and wrong.routing is None


@pytest.mark.parametrize(
    ("high7", "high8", "high9"), tuple(product((False, True), repeat=3))
)
def test_all_binary_routing_combinations(high7, high8, high9):
    values = {
        name: 0.8 if positive else 0.2
        for name, positive in zip(
            ("q7", "q8", "q9"), (high7, high8, high9), strict=True
        )
    }
    expected = {
        (False, False, False): ("reconfirm", False),
        (True, False, False): ("decline", True),
        (False, False, True): ("investigate", False),
        (True, False, True): ("investigate", True),
        (False, True, False): ("terminate", False),
        (True, True, False): ("terminate", False),
        (False, True, True): ("clarify", False),
        (True, True, True): ("clarify", False),
    }[high7, high8, high9]
    got = route_nonapproval(RoutingSignals(**values), ROUTING)
    assert (got.destination, got.decline_proposal) == expected


def test_uncertain_or_invalid_routes_never_take_autonomous_actions():
    with pytest.raises(ValidationError):
        ConfidenceRegions(low=0.4, high=0.4)
    for data in (
        RoutingSignals(q7=0.5, q8=0.1, q9=0.9),
        RoutingSignals(q7=0.9, q8=0.5, q9=0.1),
        RoutingSignals(q7=0.9, q8=0.9, q9=0.5),
        RoutingSignals(q7=None, q8=0.9, q9=0.1),
    ):
        assert route_nonapproval(data, ROUTING).destination == "clarify"
    assert (
        route_nonapproval(RoutingSignals(q7=0.5, q8=0.9, q9=0.1), ROUTING).destination
        == "terminate"
    )
    missing = evaluate_classification(None, ROUTING)
    assert missing.authorization.technical_failure and missing.routing is None


@pytest.mark.parametrize("failure", ("timeout", "bad_body"))
def test_transport_or_envelope_failure(failure, monkeypatch):
    def send(client, request, **kwargs):
        if failure == "timeout":
            raise httpx.ReadTimeout("private", request=request)
        return httpx.Response(200, request=request, content=b"{")

    monkeypatch.setattr(httpx.Client, "send", send)
    response = classify(STATE, JevSettings(api_key=SecretStr("fake"), model=MODEL))
    assert isinstance(response.result, Classification)
    result = evaluate_classification(response.result, ROUTING)
    assert result.authorization.technical_failure and result.routing is None
