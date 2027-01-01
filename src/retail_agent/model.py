"""Shared Chat Completions configuration for agents and the customer simulator."""

import os

import litellm

DEFAULT_MODEL = "gpt-6-luna"


def model_name() -> str:
    return os.getenv("RETAIL_MODEL", "").strip() or DEFAULT_MODEL


def chat_options(model: str) -> dict:
    name = model.removeprefix("openai/")
    if name != DEFAULT_MODEL and not name.startswith(f"{DEFAULT_MODEL}-"):
        return {"temperature": 0}

    if name not in litellm.model_cost:
        # The locked LiteLLM catalog predates Luna. Register OpenAI's standard
        # text rates so the same estimator works for τ-bench and our agent.
        litellm.register_model(
            {
                name: {
                    "litellm_provider": "openai",
                    "mode": "chat",
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "input_cost_per_token": 0.10 / 1_000_000,
                    "cache_read_input_token_cost": 0.01 / 1_000_000,
                    "output_cost_per_token": 0.50 / 1_000_000,
                }
            }
        )
    return {
        "temperature": 0,
        "reasoning_effort": "none",
        "allowed_openai_params": ["reasoning_effort"],
    }
