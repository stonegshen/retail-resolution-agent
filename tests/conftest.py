"""Keep τ-bench imports offline during test collection."""

import os

import httpx
import pytest

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"


@pytest.fixture(autouse=True)
def offline_http(monkeypatch):
    """A model-enabled adapter must never reach a live API in this suite."""

    def block(*args, **kwargs):
        pytest.fail("Unexpected HTTP request in an offline test")

    monkeypatch.setattr(httpx.Client, "send", block)
