"""LLM clients.

GroqLLM: OpenAI-compatible chat API with a concurrency limit, retries with
exponential backoff + jitter (honours Retry-After), a content-addressed disk
cache (re-runs cost nothing and are reproducible) and token accounting.

FakeLLM: deterministic offline stand-in, so the whole pipeline and its tests
run without an API key.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx


class LLMError(RuntimeError):
    pass


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, usage: dict) -> None:
        self.calls += 1
        self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Completion:
    text: str
    usage: dict = field(default_factory=dict)
    cached: bool = False


def load_env_file(path: str | Path) -> None:
    """Minimal .env reader (KEY=VALUE lines). Existing env vars win."""
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class GroqLLM:
    URL = "https://api.groq.com/openai/v1/chat/completions"
    RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504}

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        concurrency: int = 4,
        max_retries: int = 6,
        cache_dir: str | Path | None = ".cache/llm",
        timeout: float = 180.0,
        max_tokens: int = 8192,
        reasoning_effort: str | None = None,
        tpm_limit: int | None = None,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise LLMError("GROQ_API_KEY is not set (export it or pass --env-file)")
        self.max_retries = max_retries
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.tpm_limit = tpm_limit
        self.usage = Usage()
        self._sem = asyncio.Semaphore(concurrency)
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def aclose(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    def _completion_budget(self, messages: list[dict]) -> int:
        """Groq counts prompt + requested completion against the tokens-per-minute limit,
        so a long prompt with a large max_completion_tokens is refused outright (HTTP 413).
        Shrink the completion allowance to fit instead."""
        if not self.tpm_limit:
            return self.max_tokens
        est_prompt = len(json.dumps(messages, ensure_ascii=False)) // 3  # conservative chars/token
        budget = self.tpm_limit - est_prompt - 300
        if budget < 1024:
            raise LLMError(f"request too large for the {self.tpm_limit} tokens/min limit (~{est_prompt} prompt tokens)")
        return min(self.max_tokens, budget)

    def _cache_path(self, payload: dict, cache_key: str | None) -> Path | None:
        if not self.cache_dir:
            return None
        digest = hashlib.sha256(json.dumps([payload, cache_key], sort_keys=True).encode()).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.json"

    async def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.7,
        cache_key: str | None = None,
        purpose: str = "",
        effort: str | None = None,
    ) -> Completion:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": self._completion_budget(messages),
        }
        if effort or self.reasoning_effort:
            payload["reasoning_effort"] = effort or self.reasoning_effort

        path = self._cache_path(payload, cache_key)
        if path and path.exists():
            self.usage.cache_hits += 1
            cached = json.loads(path.read_text())
            return Completion(cached["text"], cached.get("usage", {}), cached=True)

        async with self._sem:
            data = await self._post(payload)
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        usage = data.get("usage") or {}
        self.usage.add(usage)
        if choice.get("finish_reason") == "length":
            # not cached: a cut-off answer must not be replayed on the next run
            raise LLMError(f"output truncated at {payload['max_completion_tokens']} completion tokens")
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"text": text, "usage": usage}))
        return Completion(text, usage)

    async def _post(self, payload: dict) -> dict:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            retry_after = None
            try:
                # Hard deadline: httpx's timeouts are per read, so a connection that trickles
                # bytes (or stalls mid-response) can otherwise hang a whole run.
                resp = await asyncio.wait_for(
                    self._client.post(self.URL, json=payload, headers=headers), self._timeout)
            except (httpx.TransportError, asyncio.TimeoutError) as e:
                last_error = e if isinstance(e, httpx.TransportError) else LLMError("request exceeded deadline")
            else:
                if resp.status_code == 200:
                    return resp.json()
                last_error = LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                if resp.status_code not in self.RETRYABLE:
                    raise last_error
                retry_after = resp.headers.get("retry-after")
            if attempt == self.max_retries:
                break
            self.usage.retries += 1
            delay = min(60.0, 2.0**attempt) * (0.5 + random.random())  # backoff + jitter
            if retry_after:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass
            await asyncio.sleep(delay)
        raise LLMError(f"giving up after {self.max_retries + 1} attempts: {last_error}")


class FakeLLM:
    """Offline LLM backed by the hand-written bank in examples.py.

    - purpose="generate": returns bank task (variation % len(bank)).
    - purpose="repair":   returns the bank entry's repaired version, if any.
    - purpose="harden":   returns the bank entry's hardened version, if any
                          (otherwise the same task, which fails the not_harder check).
    - purpose="solve":    returns the golden solution with the entry's p_solve
                          probability (deterministic per attempt), else a stub.
    """

    def __init__(self, model: str = "fake"):
        from .examples import BANK

        self.model = model
        self.bank = BANK
        self.usage = Usage()

    async def aclose(self) -> None:
        pass

    def _entry_for(self, text: str) -> dict:
        entries = self.bank + [e["hardened"] for e in self.bank if "hardened" in e]
        for entry in entries:
            if f"`{entry['entry_point']}`" in text or f"def {entry['entry_point']}(" in text:
                return entry
        raise LLMError("FakeLLM: no bank entry matches this request")

    async def complete(self, messages, *, temperature=0.7, cache_key=None, purpose="", effort=None) -> Completion:
        from .generate import render_tagged

        self.usage.add({"prompt_tokens": 0, "completion_tokens": 0})
        last = messages[-1]["content"]
        if purpose == "generate":
            variation = int(cache_key.rsplit(":", 1)[-1]) if cache_key else 0
            return Completion(render_tagged(self.bank[variation % len(self.bank)]))
        if purpose == "repair":
            original = messages[-2]["content"]
            entry = self._entry_for(original)
            return Completion(render_tagged({**entry, **entry.get("repaired", {})}))
        if purpose == "harden":
            entry = self._entry_for(last)
            return Completion(render_tagged(entry.get("hardened", entry)))
        if purpose == "clarify":
            entry = self._entry_for(messages[-2]["content"])
            return Completion(f"<prompt>\n{entry.get('clarified_prompt', entry['prompt'])}\n</prompt>")
        if purpose == "solve":
            entry = self._entry_for(last)
            roll = int(hashlib.sha256(str(cache_key).encode()).hexdigest(), 16) % 1000 / 1000
            code = entry["golden_solution"] if roll < entry["p_solve"] else entry["starter_code"]
            return Completion(f"Here is my solution:\n```python\n{code}\n```")
        raise LLMError(f"FakeLLM: unknown purpose {purpose!r}")
