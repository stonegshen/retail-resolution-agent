# Architecture

[Local setup](setup.md) · [Evaluation and limitations](evaluation.md)

Retail customers expect a fast answer about whether an order can be cancelled. A cancellation can also affect payment and order records, so the workflow needs evidence of account ownership, an eligible order, and approval of the exact action. The prototype exercises those checks against a simulated retail environment.

## Implemented cancellation flow

```mermaid
flowchart TD
    Request["Customer requests cancellation"] --> Identity["Agent collects identifiers"]
    Identity --> Auth["τ²-bench identity lookup establishes the account"]
    Auth --> Profile["Python requests the authenticated profile"]
    Profile --> Target["Python checks the proposed target against customer evidence and the profile"]
    Target --> Lookup["Python requests details for the selected order"]
    Lookup --> Eligible{"Owned and eligible pending order?"}
    Eligible -->|No| SafeReply["Explain the restriction or request clarification"]
    Eligible -->|Yes| Proposal["Model proposes an allowed reason; Python presents the exact action"]
    Proposal --> Reply{"Interpret customer reply"}
    Reply -->|Correction or objective change| Investigation["Invalidate dependent evidence and resume investigation"]
    Investigation --> Target
    Reply -->|Rejection or withdrawal| Close["Decline the action or end the request"]
    Reply -->|Ambiguous| Fresh["Python re-presents the same proposal"]
    Fresh --> Reply
    Reply -->|Explicit approval| Gate["Python revalidates evidence, arguments and exact approval"]
    Gate -->|Blocked| SafeReply
    Gate -->|Allowed| Dispatch["τ²-bench executes one authorized cancellation"]
    Dispatch --> Verify["Python checks correlated cancellation and refund evidence"]
    Verify --> Outcome["Report verified outcome or uncertainty"]
```

Example from the successful run, with identifiers removed and wording abridged:

> **Customer:** I want to cancel my order. I ordered it by mistake.  
> **Agent:** Would you like me to cancel your order for “ordered by mistake”?  
> **Customer:** Yes, please go ahead.  
> **Agent:** Your order has been cancelled. The order shows a refund to the original payment method.

The live fixture exercised authentication, profile and order lookups before this excerpt. Its result and limits are documented in [Evaluation and limitations](evaluation.md).

## Decisions and authority

**The model interprets language.** It selects a permitted read or proposes a typed internal decision. Python supplies indexed conversation, the current objective and verified business facts. Dynamic function availability and argument restrictions narrow the menu to the workflow’s current state. Internal decisions never dispatch business tools by themselves.

**Python controls the transaction.** Each simulation gets independent state. A correlated tool result establishes identity or order facts. Python checks order references against customer evidence and the authenticated profile. Once identity and cancellation intent are established, Python retrieves the profile. After accepting a supported order selection, Python retrieves its details. These lookups are mandatory dependencies with arguments already present in verified state, so they need no separate model decision.

**Approval binds to a specific proposal.** Before preparing a write, Python checks the presented order and reason, the immediately adjacent customer reply, profile ownership, order eligibility, payment evidence, and duplicate protections. A target, identity, or material proposal change invalidates its dependent evidence. A corrected proposal requires fresh confirmation.

**Results determine what the agent reports.** Python registers one tool call for τ²-bench to dispatch, or emits one customer response. It correlates the result before updating state. Bounded recovery covers invalid model outputs and transient reads. An uncertain write is reconciled against available evidence rather than retried blindly, and the response distinguishes verified effects from uncertainty.

## Source layout and simulation boundary

| Component | Responsibility |
|---|---|
| [`agent.py`](../../src/retail_agent/agent.py) | Custom agent registration, turn adapter, and opt-in experimental confirmation adapter |
| [`state.py`](../../src/retail_agent/state.py) | Workflow state, verified facts, proposals, approvals, and execution records |
| [`context.py`](../../src/retail_agent/context.py) and [`llm.py`](../../src/retail_agent/llm.py) | Model context, dynamic tool schemas, typed output parsing, and inference |
| [`orchestrator.py`](../../src/retail_agent/orchestrator.py) | State transitions, deterministic reads, confirmation, and bounded recovery |
| [`validation.py`](../../src/retail_agent/validation.py) and [`tools.py`](../../src/retail_agent/tools.py) | Evidence and authorization checks, tool preparation, and result parsing |
| [Tests](../../tests) and [scripts](../../scripts) | Offline verification, dataset setup, and simulation entry point |

τ²-bench is an external dependency. It owns the customer simulator, retail database, tool execution, and scoring. This repository implements the custom agent and uses the benchmark’s public policy and observed tool responses. Benchmark task answers and grader data are outside the model context.
