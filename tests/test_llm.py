"""LLM client tests: retry, failover, provider extras. Fake HTTP client, no network."""

from types import SimpleNamespace as NS

import httpx2 as httpx  # the HTTP lib this openai SDK version uses
import openai
import pytest

import llm as llm_mod
from llm import LLM, FailoverLLM, strip_provider_extras


def rate_limit():
    resp = httpx.Response(429, request=httpx.Request("POST", "https://fake"))
    return openai.RateLimitError("429 RESOURCE_EXHAUSTED", response=resp, body=None)


def fake_llm(name, outcomes, base_url="https://api.groq.com/openai/v1"):
    """An LLM whose HTTP call returns/raises the given outcomes in order."""
    llm = LLM("key", base_url, "m", max_retries=1, name=name)
    llm.sent = []

    def create(**kw):
        llm.sent.append(kw["messages"])
        out = outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return NS(choices=[NS(message=out)], usage=None)

    llm.client = NS(chat=NS(completions=NS(create=create)))
    return llm


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)


def test_retry_then_success():
    ok = NS(content="hi", tool_calls=None)
    llm = fake_llm("a", [rate_limit(), ok])
    assert llm.chat([]) is ok and len(llm.sent) == 2


def test_failover_after_retries_exhausted_and_stays():
    primary = fake_llm("gemini", [rate_limit(), rate_limit()])  # 1 try + 1 retry, both 429
    backup = fake_llm("groq", [NS(content="one", tool_calls=None), NS(content="two", tool_calls=None)])
    llm = FailoverLLM([primary, backup])

    assert llm.chat([]).content == "one" and llm.provider == "groq"
    assert llm.chat([]).content == "two"
    assert len(primary.sent) == 2  # not retried again after failover: we stay on groq


def test_last_provider_failure_is_raised():
    llm = FailoverLLM([fake_llm("a", [rate_limit()] * 2), fake_llm("b", [rate_limit()] * 2)])
    with pytest.raises(openai.RateLimitError):
        llm.chat([])


def test_gemini_extras_stripped_for_other_providers():
    msgs = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {}, "extra_content": {"google": {}}}],
        }
    ]
    assert "extra_content" not in strip_provider_extras(msgs)[0]["tool_calls"][0]
    assert "extra_content" in msgs[0]["tool_calls"][0]  # original history untouched

    gemini = fake_llm("g", [NS(content="x", tool_calls=None)], base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    other = fake_llm("o", [NS(content="x", tool_calls=None)])
    gemini.chat(msgs)
    other.chat(msgs)
    assert "extra_content" in gemini.sent[0][0]["tool_calls"][0]
    assert "extra_content" not in other.sent[0][0]["tool_calls"][0]
