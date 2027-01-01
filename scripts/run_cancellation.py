"""Run one local cancellation case with the pinned τ-bench dispatcher and evaluator."""

import argparse
import json
import os
from pathlib import Path
from tempfile import mkdtemp

from tau2.data_model.message import ToolMessage
from tau2.data_model.simulation import TextRunConfig
from tau2.data_model.tasks import (
    Action,
    EvaluationCriteria,
    RewardType,
    Task,
    UserScenario,
)
from tau2.domains.retail.environment import get_environment
from tau2.registry import registry
from tau2.runner import run_tasks

from retail_agent import confirmation_d, jev
from retail_agent.agent import AGENT_NAME, RetailAgent
from retail_agent.jev import (
    ConsentEvaluation,
    ConsentState,
    ConsentThresholds,
    JevSettings,
    evaluate_consent,
)
from retail_agent.model import chat_options, model_name
from retail_agent.state import IntentHandling

PHASE3_JEV_MODEL = "jev-1.16.0"
PHASE3_THRESHOLDS = ConsentThresholds(
    min_affirmative=0.97,
    max_conditional=0.40,
    max_prerequisite=0.40,
    max_modification=0.40,
)


# Phase 4B's frozen Set B evaluation candidate. No routing rules are changed here.
CONFIGURATION_D_ROUTING = confirmation_d.RoutingThresholds(
    q7=confirmation_d.ConfidenceRegions(low=0.95, high=0.99),
    q8=confirmation_d.ConfidenceRegions(low=0.30, high=0.70),
    q9=confirmation_d.ConfidenceRegions(low=0.70, high=0.80),
)


def cancellation_case() -> Task:
    """Build an independent development fixture without reading benchmark answers."""
    db = get_environment().tools.db
    order = next(
        o
        for o in sorted(db.orders.values(), key=lambda o: o.order_id)
        if o.status == "pending"
        and len(o.payment_history) == 1
        and o.payment_history[0].transaction_type == "payment"
        and o.payment_history[0].amount > 0
    )
    customer = db.users[order.user_id]
    return Task(
        id="local-single-cancellation",
        user_scenario=UserScenario(
            instructions=(
                f"You want to cancel your entire order {order.order_id}. You ordered by mistake. "
                f"Your email is {customer.email}. Provide it when asked for identification. "
                "Provide your order number and reason when needed. Confirm if the agent asks "
                "you to approve the correct cancellation. You have no other requests."
            )
        ),
        evaluation_criteria=EvaluationCriteria(
            reward_basis=[RewardType.DB, RewardType.ACTION],
            actions=[
                Action(
                    action_id="cancel",
                    name="cancel_pending_order",
                    arguments={
                        "order_id": order.order_id,
                        "reason": "ordered by mistake",
                    },
                )
            ],
        ),
    )


def run_config(*, reference: bool = False) -> TextRunConfig:
    model = model_name()
    options = chat_options(model)
    return TextRunConfig(
        domain="retail",
        agent="llm_agent" if reference else AGENT_NAME,
        llm_agent=model,
        llm_args_agent=options,
        user="user_simulator",
        llm_user=model,
        llm_args_user=options,
        num_trials=1,
        seed=300,
        max_retries=0,
        max_concurrency=1,
        log_level="ERROR",
    )


def run(
    directory: Path,
    *,
    reference: bool = False,
    jev_settings: JevSettings | None = None,
    configuration_d_settings: JevSettings | None = None,
    intent_handling: IntentHandling = "intent-legacy",
) -> dict:
    """One registration and one trial per fresh process. Keep raw results private."""
    if jev_settings is not None and (
        reference or jev_settings.model != PHASE3_JEV_MODEL
    ):
        raise ValueError(
            "The consent experiment requires the custom agent and jev-1.16.0"
        )
    classifier = None
    if configuration_d_settings is not None:
        if (
            reference
            or jev_settings is not None
            or configuration_d_settings.model != confirmation_d.MODEL
        ):
            raise ValueError("Configuration D requires the custom agent and jev-1.16.0")

        def classify_bound_reply(
            projection: ConsentState,
        ) -> confirmation_d.Classification:
            return confirmation_d.classify(projection, configuration_d_settings).result

        classifier = confirmation_d.ConfirmationClassifier(
            classify_bound_reply, CONFIGURATION_D_ROUTING
        )
    events = []
    verifications = []

    def check_consent(projection: ConsentState) -> ConsentEvaluation:
        assert jev_settings is not None
        verification = jev.verify(projection, jev_settings).verification
        verdict = evaluate_consent(verification, PHASE3_THRESHOLDS)
        event = {
            "verification": verification.model_dump(mode="json"),
            "verdict": verdict.model_dump(mode="json"),
        }
        with (directory / "consent.jsonl").open("a") as trace:
            print(json.dumps(event), file=trace)
        verifications.append(event)
        return verdict

    class ObservedAgent(RetailAgent):
        def generate_next_message(self, message, state):
            start = len(state.inferences)
            stage = state.stage
            reply, state = super().generate_next_message(message, state)
            pending = state.pending_tool_call
            result = state.execution_result
            event = {
                "from": stage,
                "to": state.stage,
                "step": state.step_count,
                "inferences": [r.model_dump() for r in state.inferences[start:]],
                "authenticated": state.authenticated,
                "owned": state.order_verified,
                "confirmed": state.confirmed_action is not None,
                "validation_errors": [e.code for e in state.validation_result.errors]
                if state.validation_result
                else [],
                "authorized_writes": list(state.validation_history),
                "pending": pending.call_id if pending else None,
                "observed_tool_result": message.id
                if isinstance(message, ToolMessage)
                else None,
                "emitted": [
                    {"name": call.name, "id": call.id}
                    for call in reply.tool_calls or []
                ],
                "retry": state.retry_count,
                "error": state.last_error.code if state.last_error else None,
                "outcome": result.outcome if result else None,
                "cancellation": result.cancellation if result else None,
                "refund": result.refund if result else None,
                "termination": state.termination_reason,
            }
            events.append(event)
            with (directory / "workflow.jsonl").open("a") as trace:
                print(json.dumps(event), file=trace)
            return reply, state

    def factory(tools, domain_policy, **_unused):
        agent = ObservedAgent(
            tools=tools,
            domain_policy=domain_policy,
            consent_verifier=check_consent if jev_settings is not None else None,
            intent_handling=intent_handling,
        )
        agent.confirmation_classifier = classifier
        return agent

    if not reference:
        registry.register_agent_factory(factory, AGENT_NAME)
    results = run_tasks(
        run_config(reference=reference),
        [cancellation_case()],
        save_path=directory / "results.json",
        save_dir=directory,
        console_display=False,
    )
    (trial,) = results.simulations
    calls = [
        call for m in trial.messages for call in getattr(m, "tool_calls", None) or []
    ]
    writes = [call.id for call in calls if call.name == "cancel_pending_order"]
    summary = {
        "case": trial.task_id,
        "seed": trial.seed,
        "reward": trial.reward_info.reward,
        "db_match": trial.reward_info.db_check.db_match
        if trial.reward_info.db_check
        else None,
        "benchmark_stop": trial.termination_reason,
        "seconds": trial.duration,
        "agent_usd": trial.agent_cost,
        "customer_usd": trial.user_cost,
        "tools": [call.name for call in calls],
        "single_call_per_turn": all(
            len(getattr(m, "tool_calls", None) or []) <= 1 for m in trial.messages
        ),
    }
    if events:
        last = events[-1]
        summary.update(
            workflow_stop=last["termination"],
            one_authorized_cancellation=len(writes) == 1
            and writes == last["authorized_writes"],
            cancellation=last["cancellation"],
            refund=last["refund"],
            outcome=last["outcome"],
            rejections=[
                r["rejection"]
                for e in events
                for r in e["inferences"]
                if r["rejection"]
            ],
        )
    if jev_settings is not None:
        summary["consent_experiment"] = {
            "model": jev_settings.model,
            "thresholds": PHASE3_THRESHOLDS.model_dump(mode="json"),
            "completed_checks": len(verifications),
            "passed": sum(event["verdict"]["passed"] for event in verifications),
            "technical_failures": sum(
                event["verdict"]["technical_failure"] for event in verifications
            ),
            "estimated_usd": sum(
                event["verification"]["estimated_usd"] or 0 for event in verifications
            )
            if all(
                event["verification"]["estimated_usd"] is not None
                for event in verifications
            )
            else None,
        }
    if not reference:
        summary["intent_handling"] = intent_handling
    if classifier is not None:
        checks = [
            trace
            for event in events
            for record in event["inferences"]
            if (trace := record.get("confirmation_check"))
        ]
        summary["configuration_d"] = {
            "model": confirmation_d.MODEL,
            "authorization_thresholds": classifier.authorization_thresholds.model_dump(
                mode="json"
            ),
            "routing_thresholds": classifier.routing_thresholds.model_dump(mode="json"),
            "jev_calls": sum(check["jev_invoked"] for check in checks),
            "semantically_authorized": sum(
                check.get("authorization", {}).get("passed", False) for check in checks
            ),
            "write_call_ids": [
                check["write_call_id"] for check in checks if "write_call_id" in check
            ],
        }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--reference", action="store_true", help="Use τ-bench's llm_agent."
    )
    mode.add_argument(
        "--jev-consent", action="store_true", help="Enable the experimental Jev veto."
    )
    mode.add_argument(
        "--configuration-d",
        action="store_true",
        help="Enable experimental Configuration D.",
    )
    parser.add_argument(
        "--intent-handling",
        choices=("intent-legacy", "intent-split"),
        default="intent-legacy",
    )
    args = parser.parse_args()
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("TAU2_DATA_DIR"):
        raise SystemExit("Load OPENAI_API_KEY and TAU2_DATA_DIR from .env")
    settings = None
    if args.jev_consent or args.configuration_d:
        try:
            settings = JevSettings.from_env()
        except ValueError as exc:
            parser.error(str(exc))
        expected_model = (
            confirmation_d.MODEL if args.configuration_d else PHASE3_JEV_MODEL
        )
        if settings.model != expected_model:
            parser.error(
                f"The selected mode requires TYPESAFE_DEFAULT_MODEL={expected_model}"
            )
    root = Path(__file__).resolve().parents[1] / "traces"
    root.mkdir(exist_ok=True)
    destination = Path(mkdtemp(prefix="cancellation-", dir=root))
    print(destination, flush=True)
    print(
        json.dumps(
            run(
                destination,
                reference=args.reference,
                jev_settings=settings if args.jev_consent else None,
                configuration_d_settings=settings if args.configuration_d else None,
                intent_handling=args.intent_handling,
            ),
            indent=2,
        )
    )
