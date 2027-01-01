"""Exercise the fixed decision benchmark without dispatching tools or contacting models."""

from pathlib import Path
from runpy import run_path
from unittest.mock import patch

from tau2.domains.retail.environment import get_environment

from retail_agent import llm
from retail_agent.model import DEFAULT_MODEL
from retail_agent.state import InferenceRecord

benchmark = run_path(str(Path(__file__).parents[1] / "scripts/evaluate_option_a.py"))


def test_all_expected_decisions_and_mixed_recovery():
    env = get_environment()
    rows = []
    for group, texts in benchmark["CASES"].items():
        assert len(set(texts)) == 5
        for i in range(5):
            _, _, expected = benchmark["fixture"](group, i)

            def infer(context, expected=expected):
                assert (
                    "Call exactly one advertised function"
                    in context.messages[0]["content"]
                )
                return expected, InferenceRecord(
                    stage=context.stage,
                    model=DEFAULT_MODEL,
                    latency_seconds=1,
                    decision_type=expected.decision_type,
                )

            with patch.object(llm, "infer", infer):
                row = benchmark["trial"](group, i, env)
            attempt = row["attempts"][0]
            assert "respond" in attempt["functions"]
            assert "respond" not in attempt["allowed"]
            assert "cancel_pending_order" not in attempt["functions"]
            assert row["resolved"], (group, i)
            rows.append(row)
    assert benchmark["summarize"](rows)["accepted"]
    _, _, expected = benchmark["fixture"]("email", 0)
    record = InferenceRecord(stage="identify", model=DEFAULT_MODEL, latency_seconds=1)
    mixed = record.model_copy(
        update={"error": "invalid_output", "rejection": "mixed_content"}
    )
    with patch.object(llm, "infer", side_effect=[(None, mixed), (expected, record)]):
        rows[0] = benchmark["trial"]("email", 0, env)
    result = benchmark["summarize"](rows)
    assert result["first_structural"] == result["first_correct"] == 24
    assert result["mixed"] == result["corrections"] == result["recovered"] == 1
    assert not result["accepted"] and not result["unresolved"]


def test_acknowledgment_is_valid_but_fails_to_advance():
    response = llm.IdentityResponse(decision_type="respond", kind="acknowledge")
    record = InferenceRecord(stage="identify", model=DEFAULT_MODEL, latency_seconds=1)
    with patch.object(llm, "infer", return_value=(response, record)):
        row = benchmark["trial"]("missing", 0, get_environment())
    assert row["attempts"][0]["structural"]
    assert not row["attempts"][0]["correct"] and not row["resolved"]
