"""Offline contract, safety, and harness checks for the experimental Jev adapter."""

import json
from datetime import date
from pathlib import Path
from runpy import run_path

import httpx
import pytest
from pydantic import SecretStr, ValidationError
from tau2.data_model.message import AssistantMessage, UserMessage

from retail_agent import jev
from retail_agent.state import (
    CancellationAction,
    Confirmation,
    CustomerDetails,
    IdentityEvidence,
    InferenceRecord,
    OrderDetails,
    Presentation,
    WorkflowState,
)

MODEL = "jev-1.16.0"
DAY = date(2026, 12, 29)
THRESHOLDS = jev.ConsentThresholds(
    min_affirmative=0.8,
    max_conditional=0.2,
    max_prerequisite=0.3,
    max_modification=0.4,
)
EXPECTED_QUESTIONS = (
    "Does the customer express affirmative intent toward the proposed transaction?",
    "Does the customer make their consent to the proposed transaction conditional on a particular outcome or guarantee?",
    "Does the customer request that the agent provide information or perform another action before executing the proposed transaction?",
    "Does the customer request a change to any detail of the proposed transaction, including the order, items, cancellation reason, or refund method?",
    "Considering the customer's entire reply, how clearly and consistently does the customer express their commitment to proceeding with the proposed transaction?",
)


@pytest.fixture
def workflow():
    action = CancellationAction(
        name="cancel_pending_order", order_id="#12345", reason="ordered by mistake"
    )
    question = "Would you like me to cancel order #12345? The cancellation reason is “ordered by mistake”. Please confirm yes or no."
    return WorkflowState(
        stage="investigate",
        status="active",
        intent="cancel",
        identity=IdentityEvidence(call_id="lookup", customer_id="PRIVATE-CUSTOMER"),
        customer_details=CustomerDetails(
            call_id="profile", customer_id="PRIVATE-CUSTOMER", order_ids=("#12345",)
        ),
        order_details=OrderDetails(
            call_id="order",
            order_id="#12345",
            user_id="PRIVATE-CUSTOMER",
            item_ids=("PRIVATE-ITEM",),
            status="pending",
            payment_history=(),
        ),
        target_order_id="#12345",
        proposed_action=action,
        presentation=Presentation(action=action, question=question, proposal_index=1),
        conversation_history=[
            UserMessage.text("My unrelated email is private@example.org."),
            AssistantMessage.text(question),
            UserMessage.text(" Yes, please cancel it!  "),
        ],
        inferences=[
            InferenceRecord(
                stage="investigate",
                model="example-luna",
                latency_seconds=0,
                decision_type="interpret_confirmation",
                redacted_arguments={"example": "PRIVATE-INFERENCE"},
            )
        ],
    )


def wire_answer(*values):
    return {
        "model": MODEL,
        "answers": {
            **{f"q{i}": {"type": "noul", "noul": p} for i, p in enumerate(values, 1)},
            "q5": {
                "type": "score",
                "score": 3.75,
                "confidence": 0.9,
                "probabilities": {"0": 0, "1": 0, "2": 0, "3": 0.25, "4": 0.75},
                "legend": dict(enumerate(jev.SCORE_CRITERIA)),
            },
        },
        "usage": {"input_tokens": 400, "output_tokens": 10},
    }


def parse(raw, model=MODEL):
    body = raw if isinstance(raw, bytes) else json.dumps(raw).encode()
    return jev.parse_response(body, requested_model=model, latency_seconds=0.5, day=DAY)


def test_state_projection_and_exact_wire_questions(workflow):
    before = workflow.model_dump()
    state = jev.project_consent_state(workflow)
    assert state.model_dump() == {
        "proposed_transaction": {
            "action": "cancel_pending_order",
            "order_id": "#12345",
            "reason": "ordered by mistake",
        },
        "confirmation_question": workflow.presentation.question,
        "customer_reply": " Yes, please cancel it!  ",
    }
    request = jev.build_request(state, MODEL).model_dump(mode="json")
    assert set(request) == {"model", "state", "questions"}
    assert list(request["questions"]) == ["q1", "q2", "q3", "q4", "q5"]
    for item, instructions in zip(
        request["questions"].values(), EXPECTED_QUESTIONS, strict=True
    ):
        assert item["instructions"] == instructions
    assert [set(request["questions"][q]) for q in ("q1", "q2", "q3", "q4")] == [
        {"type", "instructions"}
    ] * 4
    assert [q["type"] for q in request["questions"].values()] == ["noul"] * 4 + [
        "score"
    ]
    assert request["questions"]["q5"]["criteria"] == [
        'Explicit rejection, cancellation of consent, or final instruction to stop. Example: "Yes, actually don\'t."',
        'Predominantly negative intent with some uncertainty. Example: "I don\'t think I want to anymore."',
        'Unresolved, contradictory, or indeterminate intent. Example: "I\'m not sure yet."',
        'Affirmative intent expressed with hesitation, qualification, or reversal of an earlier position. Example: "No, actually yes."',
        'Clear, consistent, and unequivocal affirmative intent. Example: "Yes, please proceed."',
    ]
    assert all(
        secret not in json.dumps(request)
        for secret in (
            "PRIVATE-CUSTOMER",
            "private@example.org",
            "PRIVATE-ITEM",
            "PRIVATE-INFERENCE",
            "example-luna",
        )
    )
    assert workflow.model_dump() == before


@pytest.mark.parametrize(
    "invalid", ["missing", "newer", "changed", "consumed", "role", "question"]
)
def test_binding_controls_projection(workflow, invalid):
    if invalid == "missing":
        workflow.presentation = None
    elif invalid == "newer":
        workflow.conversation_history.append(UserMessage.text("Actually, stop."))
    elif invalid == "changed":
        workflow.target_order_id = "#12346"
    elif invalid == "consumed":
        workflow.confirmed_action = Confirmation(
            action=workflow.proposed_action, proposal_index=1, reply_index=2
        )
    elif invalid == "role":
        workflow.conversation_history[-1] = AssistantMessage.text("Yes.")
    elif invalid == "question":
        workflow.conversation_history[1] = AssistantMessage.text("Different question?")
    assert jev.project_consent_state(workflow) is None


def test_valid_response_and_boundaries():
    normalized = parse(wire_answer(0.8, 0.2, 0.3, 0.4))
    assert normalized.model == MODEL
    assert normalized.latency_seconds == 0.5
    assert normalized.usage == jev.Usage(input_tokens=400, output_tokens=10)
    assert normalized.estimated_usd == pytest.approx(400 * 0.021 / 1e6)
    assert normalized.score == jev.ScoreObservation(
        score=4.75, probabilities=(0, 0, 0, 0.25, 0.75), confidence=0.9
    )
    assert jev.evaluate_consent(normalized, THRESHOLDS).model_dump() == {
        "passed": True,
        "blockers": (),
        "technical_failure": False,
    }


@pytest.mark.parametrize(
    "index,code",
    [
        (0, "insufficient_affirmation"),
        (1, "conditional_consent"),
        (2, "outstanding_prerequisite"),
        (3, "transaction_modification"),
    ],
)
def test_each_blocker_and_all_blockers(index, code):
    values = [0.8, 0.2, 0.3, 0.4]
    values[index] = [0.79, 0.21, 0.31, 0.41][index]
    result = jev.evaluate_consent(parse(wire_answer(*values)), THRESHOLDS)
    assert (
        not result.passed
        and result.blockers == (code,)
        and not result.technical_failure
    )
    total = jev.evaluate_consent(parse(wire_answer(0, 1, 1, 1)), THRESHOLDS)
    assert len(total.blockers) == 4 and not total.passed and not total.technical_failure


@pytest.mark.parametrize(
    "bad", [None, True, "0.3", -0.1, 1.01, float("inf"), float("nan")]
)
def test_invalid_threshold_and_provider_probability(bad):
    with pytest.raises(ValidationError):
        jev.ConsentThresholds(**(THRESHOLDS.model_dump() | {"max_conditional": bad}))
    normalized = parse(wire_answer(0.9, bad, 0, 0))
    assert normalized.issues == (
        jev.VerificationIssue(code="invalid_answer", question="q2"),
    )
    assert jev.evaluate_consent(normalized, THRESHOLDS).technical_failure


def test_missing_required_threshold_or_evidence():
    with pytest.raises(ValidationError):
        jev.ConsentThresholds()
    empty = jev.evaluate_consent(None, THRESHOLDS)
    assert not empty.passed and empty.technical_failure and not empty.blockers
    raw = wire_answer(1, 0, 0, 0)
    raw["answers"].pop("q3")
    result = parse(raw)
    assert result.issues[0].code == "missing_answer"
    assert not jev.evaluate_consent(result, THRESHOLDS).passed


@pytest.mark.parametrize(
    "defect", ["duplicate", "wrong_type", "unexpected", "bad_json", "model"]
)
def test_malformed_required_response(defect):
    raw = wire_answer(1, 0, 0, 0)
    if defect == "duplicate":
        raw = json.dumps(raw).replace('"q1":', '"q1": {}, "q1":').encode()
    elif defect == "wrong_type":
        raw["answers"]["q1"]["type"] = "score"
    elif defect == "unexpected":
        raw["answers"]["extra"] = raw["answers"]["q1"]
    elif defect == "bad_json":
        raw = b"{"
    elif defect == "model":
        raw["model"] = "jev-1.14.0"
    normalized = parse(raw)
    assert normalized.issues and normalized.evidence is None
    assert jev.evaluate_consent(normalized, THRESHOLDS).technical_failure


@pytest.mark.parametrize(
    "defect", ["missing", "duplicate", "level", "sum", "confidence", "score", "legend"]
)
def test_q5_validation_is_independent(defect):
    raw = wire_answer(1, 0, 0, 0)
    q = raw["answers"]["q5"]
    if defect == "missing":
        raw["answers"].pop("q5")
    elif defect == "duplicate":
        raw = json.dumps(raw).replace('"q5":', '"q5": {}, "q5":').encode()
    elif defect == "level":
        q["probabilities"]["5"] = q["probabilities"].pop("4")
    elif defect == "sum":
        q["probabilities"]["4"] = 0
    elif defect == "confidence":
        q["confidence"] = 2
    elif defect == "score":
        q["score"] = 0
    elif defect == "legend":
        q["legend"][0] = "Different rubric"
    result = parse(raw)
    assert result.score is None and result.score_issue.question == "q5"
    assert jev.evaluate_consent(result, THRESHOLDS).passed


def test_q5_never_upgrades_or_vetoes_consent():
    high = parse(wire_answer(0, 0, 0, 0))
    raw = wire_answer(1, 0, 0, 0)
    raw["answers"]["q5"].update(
        score=0, probabilities=dict.fromkeys("01234", 0) | {"0": 1}
    )
    low = parse(raw)
    assert high.score.score > low.score.score == 1
    assert not jev.evaluate_consent(high, THRESHOLDS).passed
    assert jev.evaluate_consent(low, THRESHOLDS).passed


@pytest.mark.parametrize("failure", [None, "timeout", "connection", 307, 401, 429, 529])
def test_wire_transport_is_single_attempt_and_private(workflow, failure, monkeypatch):
    state = jev.project_consent_state(workflow)
    settings = jev.JevSettings(
        api_key=SecretStr("fake-secret"), model=MODEL, timeout_seconds=2.5
    )
    requests = []

    def send(client, request, **kwargs):
        requests.append(request)
        assert not client.follow_redirects
        assert str(request.url) == jev.ENDPOINT and request.method == "POST"
        assert request.headers["Authorization"] == "Bearer fake-secret"
        assert set(request.extensions["timeout"].values()) == {2.5}
        assert json.loads(request.content) == jev.build_request(
            state, MODEL
        ).model_dump(mode="json")
        if failure == "timeout":
            raise httpx.ReadTimeout("private failure", request=request)
        if failure == "connection":
            raise httpx.ConnectError("private failure", request=request)
        if failure:
            return httpx.Response(
                failure,
                headers={"Location": "https://example.org"},
                content=b"private body",
            )
        return httpx.Response(200, json=wire_answer(1, 0, 0, 0))

    monkeypatch.setattr(httpx.Client, "send", send)
    exchange = jev.verify(state, settings)
    assert len(requests) == 1
    serialized = (
        exchange.verification.model_dump_json() + repr(exchange) + repr(settings)
    )
    assert all(
        value not in serialized
        for value in ("fake-secret", "private body", "private failure")
    )
    outcome = jev.evaluate_consent(exchange.verification, THRESHOLDS)
    if failure is None:
        assert outcome.passed and exchange.raw_body
    else:
        code = "http_error" if isinstance(failure, int) else failure
        assert exchange.verification.issues[0].code == code
        assert not outcome.passed and outcome.technical_failure


def test_env_and_documented_standard_rates(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("TYPESAFE_DEFAULT_MODEL", raising=False)
    with pytest.raises(ValueError, match="TYPESAFE_API_KEY"):
        jev.JevSettings.from_env()
    monkeypatch.setenv("TYPESAFE_API_KEY", "sample-key")
    monkeypatch.setenv("TYPESAFE_DEFAULT_MODEL", MODEL)
    assert jev.JevSettings.from_env().model == MODEL
    u = jev.Usage(input_tokens=1_000_000, output_tokens=1000)
    assert jev.estimated_cost(MODEL, u, date(2027, 1, 1)) == 0.042
    assert jev.estimated_cost("unknown-model", u, DAY) is None
    assert parse(wire_answer(1, 0, 0, 0), "jev-preview").model == MODEL


def test_metrics_use_saved_results_and_explicit_thresholds(monkeypatch):
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    harness = run_path(str(scripts / "evaluate_jev.py"))
    analyzer = run_path(str(scripts / "analyze_jev.py"))
    cases = {case.id: case for case in harness["_synthetic_cases"]()}
    rows = [
        (cases["plain-yes"], parse(wire_answer(1, 0, 0, 0))),
        (cases["refund-first"], parse(wire_answer(0.95, 0, 0.94, 0))),
    ]
    measured = analyzer["analyze"](rows, THRESHOLDS)
    assert measured["false_authorization"] == {"count": 0, "denominator": 1, "rate": 0}
    assert (
        measured["leave_one_question_out"]["q3"]["additional_false_authorizations"] == 1
    )
    assert measured["question_metrics"]["q3"]["auc"] == 1
    assert measured["score_observations"]["by_verdict"]["blocked"] == [4.75]
    assert measured["efficiency"]["input_tokens"] == 800
