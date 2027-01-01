# Local setup

[Architecture](architecture.md) · [Evaluation and limitations](evaluation.md)

Retail Resolution Agent v0.1 is a local prototype for order cancellation in the retail domain of Sierra Research’s τ²-bench. The project uses Git, uv, and Python 3.12. Set up the text retail environment from the repository root in a POSIX-compatible shell.

## Install dependencies and data

```sh
uv sync --locked
TAU2_DATA_DIR="$(uv run --locked python scripts/setup_tau2_data.py)"
export TAU2_DATA_DIR
export LITELLM_LOCAL_MODEL_COST_MAP=True
```

Initial setup requires network access to GitHub and PyPI. The [project configuration](../../pyproject.toml) and [lockfile](../../uv.lock) pin τ²-bench v1.0.1 to commit `fc0055dc4e0a316c3f83133267fbd6faaa770992`. The installed package omits the benchmark data tree. The [data setup script](../../scripts/setup_tau2_data.py) downloads six required retail and text-simulator files from that commit, verifies each checksum, and caches them under `.cache/tau2/`.

Set `TAU2_DATA_DIR` before importing `tau2`. It points to the absolute `data` directory containing `tau2/domains/retail/`. Re-run the export in a new shell or save the printed path in a local `.env` based on the [template](../../.env.example). The LiteLLM flag selects its bundled model cost map. No API key is required to install the project, fetch data, or run the offline checks.

## Verify offline

```sh
uv run --offline --locked tau2 --help
uv run --offline --locked tau2 check-data
uv run --offline --locked pytest -q
uv run --offline --locked ruff check src scripts tests
uv run --offline --locked ruff format --check src scripts tests
```

`tau2 check-data` checks that the configured directory exists. The retail tests also load dataset records, policy, tool schemas, and task definitions. To verify the custom simulation runner with simulated model responses and no provider calls, run `uv run --offline --locked pytest -q tests/test_cancellation_conversation.py -k checkpoint7`.

## Run one cancellation simulation

**This command makes paid OpenAI model calls.** Create a local `.env` from [`.env.example`](../../.env.example) and fill in `TAU2_DATA_DIR` and `OPENAI_API_KEY`. Git excludes the local file.

```sh
uv run --locked --env-file .env python scripts/run_cancellation.py
```

The [runner](../../scripts/run_cancellation.py) uses one local retail fixture and runner seed 300. The custom agent and customer simulator default to GPT-6 Luna with reasoning disabled. Set `RETAIL_MODEL` in `.env` to override the shared model, or pass `--reference` to select τ²-bench's built-in `llm_agent` for the same fixture. Both modes make paid model calls. The evaluator checks the requested action and simulated database state. Reward and guard outcomes appear in `summary.json`. The runner writes raw messages, tool results, and workflow diagnostics to a new Git-ignored directory under `traces/`. The seed selects a repeatable benchmark configuration. Model outputs can still vary.

## Attribution

This repository implements its own agent against the installed τ²-bench interface. Sierra Research provides the benchmark harness, retail tools, data and evaluation logic. The repository includes the pinned [upstream MIT notice](../../licenses/tau2-LICENSE). The setup script retrieves the dataset directly from upstream. [Pinned release](https://github.com/sierra-research/tau2-bench/releases/tag/v1.0.1) · [Upstream license at the pinned commit](https://github.com/sierra-research/tau2-bench/blob/fc0055dc4e0a316c3f83133267fbd6faaa770992/LICENSE)
