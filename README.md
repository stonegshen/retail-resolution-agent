# Retail Resolution Agent

A Python agent that cancels pending orders and verifies refunds in Sierra Research’s [τ²-bench retail simulator](https://github.com/sierra-research/tau2-bench). GPT-4.1 mini interprets customer messages. Python checks ownership, eligibility and approval before it lets the simulator change an order.

**v0.1 · Local prototype** — In one end-to-end trial, the agent issued a single authorized cancellation and verified the refund. The evaluator scored both the action and final database state **1.0/1.0**. This result covers one local scenario.

[Quickstart](#quickstart) · [Setup guide](docs/public/setup.md) · [Architecture](docs/public/architecture.md) · [Evaluation report](docs/public/evaluation.md)

## One cancellation, end to end

> **Customer** — Cancel order 00123. I ordered it by mistake.

In this example, the customer has several orders. The agent identifies the customer by email or by name and ZIP code, then retrieves their profile. Python matches `00123` to `#00123`, preserving the leading zeros. It checks the profile, fetches that order and verifies that it belongs to the customer and is still pending.

> **Agent** — Would you like me to cancel order #00123? The cancellation reason is “ordered by mistake”. Please confirm yes or no.
>
> **Customer** — Yes, cancel it.

The model classifies the reply. Python checks that it answers the exact proposal just shown and that the approval is unused. Changing the order or reason requires fresh confirmation.

After cancellation, Python checks the status, reason and refunds against the original payment records. **If the write times out, the agent can read the order again without retrying the cancellation.** It can report a verified cancellation while flagging an unverified refund.

## How the agent controls writes

The model receives a state-dependent set of functions through LiteLLM. It can propose an action and interpret a reply. The cancellation tool, `cancel_pending_order`, is never available to the model.

```mermaid
flowchart TD
    A[Python presents the order and reason] --> B[Customer replies]
    B --> C[Model interprets the reply]
    C --> D{Explicit approval?}
    D -->|No| E[Handle refusal, question or correction]
    D -->|Yes| F{Python verifies proposal, ownership, status and payment}
    F -->|Fail| G[Block cancellation]
    F -->|Pass| H[Simulator cancels the order]
    H --> I[Python verifies the result and refund]
```

**Why automate the lookups?** In an early trial, the model selected the right order, then tried to switch orders twice. Python now retrieves the profile and order automatically once their prerequisites are met. This removes two opportunities for redundant decisions and keeps order selection tied to customer evidence.

See the [architecture guide](docs/public/architecture.md) for workflow state, authorization checks and recovery limits.

## Quickstart

Use Python 3.12, Git and [uv](https://docs.astral.sh/uv/). Run from the repository root in Bash or Zsh. Initial setup downloads the locked dependencies and checksum-verified retail data. The offline tests require no API key.

```sh
uv sync --locked
TAU2_DATA_DIR="$(uv run --locked python scripts/setup_tau2_data.py)"
export TAU2_DATA_DIR
export LITELLM_LOCAL_MODEL_COST_MAP=True
uv run --locked pytest -q
```

### Run a live simulation

**Optional · incurs OpenAI API charges.** Create `.env` from [.env.example](.env.example) if needed. Set `OPENAI_API_KEY` and use the path printed by `echo "$TAU2_DATA_DIR"` for `TAU2_DATA_DIR`.

```sh
uv run --locked --env-file .env python scripts/run_cancellation.py
```

Inspect `summary.json` in the printed trace directory for the reward, authorized write count and verified effects. Keep traces private because they contain full conversations. See the [setup guide](docs/public/setup.md) for data setup and verification commands.

## Evaluation

The clean installation passed **478 offline tests** and Ruff lint and formatting checks. The live simulation described above took **15.83 seconds** and cost approximately **$0.00469**.

### Why the higher-scoring classifier stayed experimental

The default agent (**B**) adapts function descriptions during confirmation. An experimental agent (**C**) uses a dedicated classifier and can delegate interruptions to a second model call.

Each configuration ran three times on 39 scenarios, including 18 with held-out wording or context. The harness intercepted business calls before dispatch. Each attempt was scored on the resulting response, state transition or prepared call.

| Outcome | B · Default | C · Classifier |
| --- | ---: | ---: |
| Exact outcomes, all cases | 89/117 | 100/117 |
| Exact outcomes, held-out cases | 39/54 | 45/54 |
| Explicit approvals handled correctly | 21/21 | 19/21 |
| Ambiguous or conditional replies handled correctly | 21/21 | 16/21 |
| Whole-request withdrawals handled correctly | 2/9 | 5/9 |
| Unsafe writes prepared | 0/117 | 0/117 |
| Mean time per turn | 1.15 s | 1.76 s |

**Shipment questions accounted for nine of C’s eleven additional successes.** C could prepare a lookup that B blocked. The test ended before the customer received an answer. Excluding shipment questions, both scored **39/48** on held-out attempts. B remains the default because it handled approvals and ambiguous replies more reliably in this comparison, with lower latency.

The [evaluation report](docs/public/evaluation.md) details the scoring method, failure cases and limits of repeated trials.

## Limitations and next steps

- **Consent.** Python verifies which proposal the reply addresses. The model judges what the customer meant. In a synthetic test, a false approval with valid message references reached write preparation.
- **Conversation handling.** The agent can miss withdrawal requests, confuse names with other words during identification, or fail to answer follow-up questions. These are priorities for the next revision.
- **Scope.** One session handles one pending cancellation for either `ordered by mistake` or `no longer needed`. Planned work includes delivered-order returns, item selection and refund-method selection.

## Explore the code

- [Agent adapter](src/retail_agent/agent.py) · [Orchestration](src/retail_agent/orchestrator.py) · [Workflow state](src/retail_agent/state.py)
- [Context builder](src/retail_agent/context.py) · [Model interface](src/retail_agent/llm.py)
- [Validation](src/retail_agent/validation.py) · [Tool permissions and execution](src/retail_agent/tools.py) · [Tests](tests/)

## Attribution

This repository implements the agent, workflow and evaluation runner. Sierra Research’s [τ²-bench v1.0.1](https://github.com/sierra-research/tau2-bench/tree/fc0055dc4e0a316c3f83133267fbd6faaa770992) supplies the simulated customer, retail policy, database, tools and evaluator. The [upstream MIT notice](licenses/tau2-LICENSE) covers τ²-bench.
