# Evaluation and limitations

[Architecture](architecture.md) · [Local setup](setup.md)

Retail Resolution Agent v0.1 is an actively developed cancellation prototype. Its evaluation covers three distinct levels. The offline suite verifies Python behavior with mocked inference. Controlled evaluations submit selected model-facing decisions and intercept all business tool dispatch. End-to-end simulations execute against the pinned τ²-bench retail database.

## Verified cancellation

In one live simulation on the local cancellation fixture, the default agent authenticated the customer, retrieved the profile and order, retained the stated reason, obtained explicit confirmation, and executed one authorized cancellation. The correlated result verified cancellation and a matching refund to the original payment method. τ²-bench recorded **1.0 action reward and 1.0 database reward**. The run took **15.83 seconds** and had an estimated inference cost of **$0.00469** across the agent and customer simulator.

Two earlier runs of the same local fixture scored 0.0. The first stopped during target selection. The second selected an order and then attempted to select it again instead of reading its details. Deterministic retrieval after accepted selection removed that extra decision on the successful path. This is one verified success on a local fixture. Published benchmark split performance and general reliability remain unmeasured.

## Controlled evaluations

GPT-4.1 mini ran at temperature zero in both comparisons. Each comparison held the paired requests constant except for the interface being tested. Costs are inference estimates from the recorded requests, and the experiments used a fixed development or held-out fixture set. The public checkout includes the executable cancellation workflow and offline tests. These tables summarize controlled runs whose raw inputs and outputs are kept in a local evaluation archive.

| Comparison | Design | Exact outcomes | What the result supports |
|---|---|---:|---|
| Original descriptions versus dynamic descriptions | 21 fixtures, five repeats per arm, 210 calls | **59/105 → 78/105** | Confirmation-specific descriptions improved repeatability on the fixed fixtures. There were five unsupported reason replacements with the original descriptions and none with the dynamic version. Neither arm prepared an unsafe write. |
| B versus C, historical fixtures | 21 fixtures, three attempts per arm | **50/63 → 55/63** | Dedicated classification improved the measured historical outcomes. Some historical replies matched embedded classifier examples. |
| B versus C, held-out wording | 18 fixtures, three attempts per arm | **39/54 → 45/54** | More exact outcomes on revised wording in familiar scenario families, primarily due to shipment-read preparation. |

### Configuration B and experimental Configuration C

**B is the default simulation configuration.** It keeps a unified function menu and adds confirmation-specific descriptions only when a fresh customer reply is bound to an outstanding proposal.

**C is opt-in through the experimental adapter.** It exposes a single confirmation classifier on that turn. A detected interruption consumes the presentation and can trigger one additional investigation inference using the same customer message. Any subsequent write still needs a fresh, exact confirmation.

| Combined B/C comparison | B | C |
|---|---:|---:|
| Exact workflow outcomes | 89/117 | 100/117 |
| Explicit approvals with the expected action prepared | 21/21 | 19/21 |
| Ambiguity and conditional consent | 21/21 | 16/21 |
| Shipment follow-up reads prepared | 0/9 | 9/9 |
| Whole-request withdrawals | 2/9 | 5/9 |
| False approvals or unsafe writes prepared | 0 | 0 |
| Inference calls | 117 | 177 |
| Mean invocation latency | 1.15 s | 1.76 s |
| Estimated cost | $0.05932 | $0.07303 |

The default remains B because C’s shipment-read gains came with regressions on explicit approvals and ambiguity. Shipment scoring stopped at preparation of a scoped read. It did not measure whether the model could subsequently answer the customer’s question. Repeated attempts measure stability on those inputs, and held-out wording preserves familiar scenario families. Neither comparison measures performance on unseen retail workflows.

## Current limitations and development priorities

- **Confirmation and withdrawal.** Short refusals, changes in scope and whole-request withdrawals remain inconsistent. One correct interpretation path does not resolve the other ways a customer can interrupt a pending proposal.
- **Semantic authorization.** Python checks which action and reply were bound. A model can still misclassify a non-consenting reply as approval. Reason provenance also depends on the model’s interpretation of the customer’s text. Zero unsafe writes in the sampled comparisons does not remove either limitation.
- **Identification.** The name-and-ZIP tool gate can treat ordinary words as evidence of names. ZIP-only inputs can therefore affect which identification functions appear.
- **Shipment and refund timing.** The order read can be masked during confirmation. The current response templates do not cover a pending shipment or provide a general refund-timing explanation.
- **Returns and evaluation breadth.** Delivered-order returns, item selection and refund-method selection are planned. Broader held-out coverage and additional end-to-end scenarios remain future work.
