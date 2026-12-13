"""Claude backend (Anthropic SDK), with the same interface as GroqLLM.

Use it as the target model to calibrate tasks against a frontier model, or as the generator.
Credentials come from the environment: ANTHROPIC_API_KEY, or an `ant auth login` profile.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import anthropic

from .llm import Completion, LLMError, Usage

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeLLM:
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        effort: str | None = "medium",
        concurrency: int = 4,
        cache_dir: str | Path | None = ".cache/llm",
        max_tokens: int = 16000,
        client: anthropic.AsyncAnthropic | None = None,
    ):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.usage = Usage()
        self._sem = asyncio.Semaphore(concurrency)
        self._client = client or anthropic.AsyncAnthropic(max_retries=6)

    async def aclose(self) -> None:
        await self._client.close()

    def _cache_path(self, payload: dict, cache_key: str | None) -> Path | None:
        if not self.cache_dir:
            return None
        digest = hashlib.sha256(json.dumps([payload, cache_key], sort_keys=True).encode()).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.json"

    async def complete(self, messages: list[dict], *, temperature: float = 0.7,
                       cache_key: str | None = None, purpose: str = "", effort: str | None = None) -> Completion:
        # Current Claude models reject sampling parameters, so `temperature` is accepted and ignored;
        # independent attempts come from separate requests (separate cache keys), not from temperature.
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        convo = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        payload = {"model": self.model, "max_tokens": self.max_tokens, "messages": convo}
        if system:
            payload["system"] = system
        if effort or self.effort:
            payload["output_config"] = {"effort": effort or self.effort}

        path = self._cache_path(payload, cache_key)
        if path and path.exists():
            self.usage.cache_hits += 1
            cached = json.loads(path.read_text())
            return Completion(cached["text"], cached.get("usage", {}), cached=True)

        try:
            async with self._sem:
                response = await self._client.beta.messages.create(
                    **payload, betas=[FALLBACK_BETA], fallbacks="default")
        except anthropic.RateLimitError as e:
            raise LLMError(f"rate limited after retries: {e}") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"HTTP {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"connection error: {e}") from e

        if response.stop_reason == "refusal":
            raise LLMError("model declined the request (refusal)")
        text = "".join(block.text for block in response.content if block.type == "text")
        usage = {"prompt_tokens": response.usage.input_tokens, "completion_tokens": response.usage.output_tokens}
        self.usage.add(usage)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"text": text, "usage": usage}))
        return Completion(text, usage)
