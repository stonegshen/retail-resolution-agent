"""Run one local cancellation case with the pinned τ-bench dispatcher and evaluator."""

import json
import os
from pathlib import Path
from tempfile import mkdtemp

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

from retail_agent.agent import AGENT_NAME, RetailAgent
from retail_agent.llm import MODEL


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


def run(directory: Path) -> dict:
    """One registration and one trial per fresh process. Keep raw results private."""
    events = []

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
        return ObservedAgent(tools=tools, domain_policy=domain_policy)

    registry.register_agent_factory(factory, AGENT_NAME)
    config = TextRunConfig(
        domain="retail",
        agent=AGENT_NAME,
        llm_agent=MODEL,
        llm_args_agent={"temperature": 0},
        user="user_simulator",
        llm_user=MODEL,
        llm_args_user={"temperature": 0},
        num_trials=1,
        seed=300,
        max_retries=0,
        max_concurrency=1,
        log_level="ERROR",
    )
    results = run_tasks(
        config,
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
    last = events[-1]
    summary = {
        "case": trial.task_id,
        "seed": trial.seed,
        "reward": trial.reward_info.reward,
        "db_match": trial.reward_info.db_check.db_match
        if trial.reward_info.db_check
        else None,
        "benchmark_stop": trial.termination_reason,
        "workflow_stop": last["termination"],
        "seconds": trial.duration,
        "agent_usd": trial.agent_cost,
        "customer_usd": trial.user_cost,
        "tools": [call.name for call in calls],
        "one_authorized_cancellation": len(writes) == 1
        and writes == last["authorized_writes"],
        "single_call_per_turn": all(
            len(getattr(m, "tool_calls", None) or []) <= 1 for m in trial.messages
        ),
        "cancellation": last["cancellation"],
        "refund": last["refund"],
        "outcome": last["outcome"],
        "rejections": [
            r["rejection"] for e in events for r in e["inferences"] if r["rejection"]
        ],
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("TAU2_DATA_DIR"):
        raise SystemExit("Load OPENAI_API_KEY and TAU2_DATA_DIR from .env")
    root = Path(__file__).resolve().parents[1] / "traces"
    root.mkdir(exist_ok=True)
    destination = Path(mkdtemp(prefix="cancellation-", dir=root))
    print(destination, flush=True)
    print(json.dumps(run(destination), indent=2))
