"""Thin LLM client: one chat call, with hand-written retry + exponential backoff,
plus FailoverLLM that moves to the next provider when one stays rate-limited."""

import random
import time

import openai
from openai import OpenAI

RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError)


def strip_provider_extras(messages: list[dict]) -> list[dict]:
    """Drop Gemini-only `extra_content` from tool calls before sending to another provider.

    Gemini needs its thought_signature back; other providers don't know the field
    and strict ones may reject the request with a 400.
    """
    out = []
    for m in messages:
        if m.get("tool_calls"):
            m = {**m, "tool_calls": [{k: v for k, v in tc.items() if k != "extra_content"} for tc in m["tool_calls"]]}
        out.append(m)
    return out


class LLM:
    def __init__(
        self, api_key: str, base_url: str, model: str, max_retries: int = 5, name: str = ""
    ):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.max_retries = max_retries
        self.name = name or model
        self.is_gemini = "googleapis.com" in base_url
        self.last_usage: dict | None = None  # token counts of the latest call, for run logs

    @property
    def provider(self) -> str:
        return self.name

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        """Return the assistant message (has .content and .tool_calls)."""
        if not self.is_gemini:
            messages = strip_provider_extras(messages)
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools or None,
                )
                self.last_usage = resp.usage.model_dump() if resp.usage else None
                return resp.choices[0].message
            except openai.BadRequestError as e:
                # Show the provider's real reason instead of a bare "400"
                body = e.response.text if e.response is not None else e
                raise RuntimeError(f"400 from provider: {body}") from e
            except RETRYABLE as e:
                if attempt == self.max_retries:
                    raise
                # 1s, 2s, 4s, 8s... plus jitter so parallel agents don't retry in sync
                delay = 2**attempt + random.random()
                print(f"[llm] {self.name}: {type(e).__name__}, retry {attempt + 1} in {delay:.1f}s")
                time.sleep(delay)


class FailoverLLM:
    """Same interface as LLM, backed by several providers tried in order.

    Each provider first does its own retries. Only when those are exhausted do we
    move on, and we *stay* on the new provider for the rest of the run: bouncing
    back to a provider that just ran out of quota would waste every next call.
    """

    def __init__(self, providers: list):
        self.providers = providers
        self.active = 0

    @property
    def current(self):
        return self.providers[self.active]

    @property
    def provider(self) -> str:
        return self.current.name

    @property
    def last_usage(self):
        return self.current.last_usage

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        while True:
            try:
                return self.current.chat(messages, tools)
            except RETRYABLE as e:
                if self.active == len(self.providers) - 1:
                    raise  # nobody left to fail over to
                failed = self.current.name
                self.active += 1
                print(f"[llm] {failed} gave up ({type(e).__name__}); failing over to {self.current.name}")
