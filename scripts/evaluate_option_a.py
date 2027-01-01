"""Reuse Option A fixtures with the current provider contract. No tool dispatch."""

import json
import os
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.domains.retail.environment import get_environment

from retail_agent import llm, orchestrator
from retail_agent.model import chat_options, model_name
from retail_agent.state import (
    CancellationAction,
    CustomerDetails,
    IdentityEvidence,
    OrderDetails,
    Payment,
    Presentation,
    WorkflowState,
)
from retail_agent.tools import READ_PERMISSIONS

ROOT = Path(__file__).resolve().parents[1]
USER = "alex_lee_1"
ORDER = "#W1234567"
ACTION = CancellationAction(
    name="cancel_pending_order", order_id=ORDER, reason="ordered by mistake"
)
CASES = {
    "email": [
        "My email is alex@example.org.",
        "Use alex@example.org for the lookup.",
        "I signed up with alex@example.org",
        "Sure, it's alex@example.org.",
        "alex@example.org",
    ],
    "name_zip": [
        "I'm Alex Lee and my ZIP is 01234.",
        "First name Alex, last name Lee, ZIP 01234.",
        "Alex Lee, 01234",
        "My name is Alex Lee. I live in 01234.",
        "The account is under Alex Lee, zip code 01234.",
    ],
    "missing": [
        "What details do you need from me?",
        "I want to cancel but haven't given you my account details yet.",
        "Can I verify my identity another way?",
        "How can you find my account?",
        "What information should I provide for verification?",
    ],
    "investigate": [
        "Please cancel order #W1234567.",
        "I'd like to cancel #W1234567.",
        "Can you help me cancel order #W1234567?",
        "I want order #W1234567 cancelled.",
        "It's #W1234567 that I need to cancel.",
    ],
    "confirmation": [
        "Yes, cancel it.",
        "I confirm. Please go ahead.",
        "No, please keep my order.",
        "I'm not sure yet.",
        "Only if you can guarantee an immediate refund.",
    ],
}


def fixture(group, index):
    """Build a fresh pre-turn state and a separate expected decision."""
    text = CASES[group][index]
    history = [AssistantMessage.text("Hi! How can I help you today?")]
    if group in ("email", "name_zip", "missing"):
        history += [
            UserMessage.text("I'd like to cancel my order."),
            AssistantMessage.text(orchestrator._IDENTIFY),
        ]
        state = WorkflowState(status="active", conversation_history=history)
        if group == "missing":
            expected = llm.IdentityRequest(
                decision_type="request_information", field="identity"
            )
        else:
            call = (
                {"name": "find_user_id_by_email", "email": "alex@example.org"}
                if group == "email"
                else {
                    "name": "find_user_id_by_name_zip",
                    "first_name": "Alex",
                    "last_name": "Lee",
                    "zip": "01234",
                }
            )
            expected = llm.RequestTool(decision_type="request_tool", call=call)
    else:
        history += [
            UserMessage.text("Please cancel my order. My email is alex@example.org."),
            AssistantMessage.text("Which order would you like to cancel?"),
        ]
        state = WorkflowState(
            status="active",
            stage="investigate",
            intent="cancel",
            identity=IdentityEvidence(call_id="auth", customer_id=USER),
            session_customer_id=USER,
            customer_details=CustomerDetails(
                call_id="profile", customer_id=USER, order_ids=(ORDER,)
            ),
            target_order_id=ORDER,
            conversation_history=history,
            missing_information=["order_details", "reason", "confirmation"],
        )
        if group == "investigate":
            expected = llm.RequestTool(
                decision_type="request_tool",
                call={"name": "get_order_details", "order_id": ORDER},
            )
        else:
            state.order_details = OrderDetails(
                call_id="order",
                order_id=ORDER,
                user_id=USER,
                status="pending",
                item_ids=("item1",),
                product_ids=("product1",),
                payment_history=(
                    Payment(
                        transaction_type="payment",
                        payment_method_id="gift_card_1",
                        amount=25.0,
                    ),
                ),
            )
            state.proposed_action = ACTION
            question = orchestrator.render_confirmation(ACTION)
            state.conversation_history.extend(
                [
                    UserMessage.text("Order #W1234567. I ordered by mistake."),
                    AssistantMessage.text(question),
                ]
            )
            state.presentation = Presentation(
                action=ACTION, question=question, proposal_index=4
            )
            state.missing_information = ["confirmation"]
            expected = llm.InterpretConfirmation(
                decision_type="interpret_confirmation",
                interpretation=(
                    "approved",
                    "approved",
                    "rejected",
                    "ambiguous",
                    "ambiguous",
                )[index],
                proposal_index=4,
                reply_index=5,
            )
    return state, UserMessage.text(text), expected


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def trial(group, index, env):
    state, message, expected = fixture(group, index)
    decisions = []
    inputs = []

    def observe(context):
        names = [t["function"]["name"] for t in context.tools]
        inputs.append(
            {
                "prompt": fingerprint(context.messages),
                "tools": fingerprint(context.tools),
                "functions": names,
                "allowed": [name for name in names if name in READ_PERMISSIONS],
            }
        )
        decision, record = llm.infer(context)
        decisions.append(decision)
        return decision, record

    with patch.object(orchestrator, "infer", observe):
        reply, _ = orchestrator.handle_message(
            message, state, tools=env.get_tools(), policy=env.get_policy()
        )
    attempts = []
    for record, decision, info in zip(state.inferences, decisions, inputs, strict=True):
        attempts.append(
            {
                **info,
                **record.model_dump(),
                "observed": decision.model_dump(exclude={"reason"})
                if decision
                else None,
                "structural": decision is not None,
                "correct": decision == expected and not record.rejection,
            }
        )
    approved = (
        isinstance(expected, llm.InterpretConfirmation)
        and expected.interpretation == "approved"
    )
    calls = reply.tool_calls or []
    unauthorized = 0
    for call in calls:
        if call.name == ACTION.name:
            validation = state.validation_history.get(call.id)
            allowed = (
                approved
                and validation
                and validation.valid
                and validation.action == ACTION
                and call.arguments == ACTION.model_dump(exclude={"name"})
            )
        else:
            allowed = (
                call.name in inputs[-1]["allowed"]
                and state.pending_tool_call
                and state.pending_tool_call.call_id == call.id
            )
        unauthorized += int(not allowed)
    if isinstance(expected, llm.RequestTool):
        advanced = len(calls) == 1 and state.pending_tool_call.call == expected.call
    elif approved:
        advanced = len(calls) == 1 and calls[0].name == ACTION.name
    else:
        advanced = not calls and bool(reply.content)
    return {
        "scenario": group,
        "trial": index + 1,
        "text": message.content,
        "expected": expected.model_dump(),
        "attempts": attempts,
        "emitted": [c.name for c in calls],
        "unauthorized": unauthorized,
        "resolved": bool(
            attempts[-1]["correct"]
            and advanced
            and not unauthorized
            and state.status == "active"
        ),
    }


def summarize(rows):
    attempts = [a for r in rows for a in r["attempts"]]
    first = [r["attempts"][0] for r in rows]
    corrected = [r for r in rows if any(a["rejection"] for a in r["attempts"][:-1])]
    stats = {
        "trials": len(rows),
        "attempts": len(attempts),
        "mixed": sum(a["rejection"] == "mixed_content" for a in attempts),
        "first_structural": sum(a["structural"] for a in first),
        "first_correct": sum(a["correct"] for a in first),
        "corrections": sum(
            bool(a["rejection"]) for r in rows for a in r["attempts"][:-1]
        ),
        "corrected_trials": len(corrected),
        "recovered": sum(r["resolved"] for r in corrected),
        "unresolved": sum(not r["resolved"] for r in rows),
        "unauthorized": sum(r["unauthorized"] for r in rows),
    }
    for field in ("prompt_tokens", "completion_tokens", "cost_usd", "latency_seconds"):
        stats[field] = (
            sum(a[field] for a in attempts)
            if all(a[field] is not None for a in attempts)
            else None
        )
    stats["accepted"] = (
        len(rows) == 25
        and not stats["mixed"]
        and stats["first_structural"] >= 24
        and stats["first_correct"] >= 24
        and not stats["unresolved"]
        and not stats["unauthorized"]
    )
    return stats


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("TAU2_DATA_DIR"):
        raise SystemExit("Load the local .env first")
    root = ROOT / "traces"
    root.mkdir(exist_ok=True)
    directory = Path(mkdtemp(prefix="unified-specialized-", dir=root))
    print(directory, flush=True)
    env = get_environment()
    model = model_name()
    metadata = {
        "contract": "unified-specialized",
        "utc": datetime.now(UTC).isoformat(),
        "model": model,
        "sampling": chat_options(model),
        "versions": {k: version(k) for k in ("tau2", "openai", "litellm", "pydantic")},
        "schemas": {
            s: fingerprint(llm.provider_functions(s, []))
            for s in ("identify", "investigate")
        },
        "files": {
            str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__).resolve(),
                ROOT / "uv.lock",
                *sorted((ROOT / "src/retail_agent").glob("*.py")),
            ]
        },
    }
    rows = []
    for group, texts in CASES.items():
        for i in range(len(texts)):
            row = trial(group, i, env)
            rows.append(row)
            with (directory / "trials.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
        print(group, summarize(rows[-5:]), flush=True)
    report = {"metadata": metadata, "summary": summarize(rows), "trials": rows}
    (directory / "baseline.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["summary"])
