"""
Multi-Provider LLM Client — Async and sync HTTP client with deterministic config,
connection pooling, and automatic model fallback.

Uses `httpx` directly so it runs cleanly without brittle third-party SDK lock-in
while supporting Groq, OpenAI, DeepSeek, OpenRouter, Gemini, Anthropic, and Ollama.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

_PROVIDER_DEFAULTS = {
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "qwen/qwen3.8-27b", "openai/gpt-oss-120b", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1/chat/completions", "gpt-4o-mini", "gpt-4o-mini", "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1/chat/completions", "deepseek-chat", "deepseek-chat", "DEEPSEEK_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "meta-llama/llama-3.3-70b-instruct", "openai/gpt-4o-mini", "OPENROUTER_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1/messages", "claude-3-5-sonnet-latest", "claude-3-5-haiku-latest", "ANTHROPIC_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/models", "gemini-2.0-flash", "gemini-2.0-flash-lite", "GEMINI_API_KEY"),
    "ollama": ("http://localhost:11434/v1/chat/completions", "llama3.1", "llama3.1", ""),
}


@dataclass(frozen=True)
class LLMConfig:
    """Resolved runtime configuration for LLM calls."""

    provider: str
    endpoint: str
    api_key: str
    primary_model: str
    fallback_model: str
    timeout_seconds: float = 12.0


def resolve_llm_config() -> Optional[LLMConfig]:
    """Resolve active LLM provider, credentials, and primary/fallback models."""
    explicit_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    provider = explicit_provider

    if not provider:
        for candidate in ("groq", "openai", "deepseek", "openrouter", "anthropic", "gemini"):
            env_key = _PROVIDER_DEFAULTS[candidate][3]
            if os.getenv(env_key, "").strip():
                provider = candidate
                break
        if not provider and os.getenv("OLLAMA_URL", "").strip():
            provider = "ollama"

    if not provider or provider not in _PROVIDER_DEFAULTS:
        return None

    default_url, default_model, default_fallback, key_var = _PROVIDER_DEFAULTS[provider]
    api_key = os.getenv(key_var, "").strip() if key_var else "ollama"
    if key_var and not api_key:
        return None

    endpoint = os.getenv("LLM_BASE_URL", "").strip() or (
        os.getenv("OLLAMA_URL", "").strip().rstrip("/") + "/v1/chat/completions"
        if provider == "ollama" and os.getenv("OLLAMA_URL", "").strip()
        else default_url
    )

    primary = (
        os.getenv("LLM_MODEL", "").strip()
        or (os.getenv("GROQ_MODEL", "").strip() if provider == "groq" else "")
        or default_model
    )
    fallback = (
        os.getenv("LLM_FALLBACK_MODEL", "").strip()
        or (os.getenv("GROQ_FALLBACK_MODEL", "").strip() if provider == "groq" else "")
        or default_fallback
    )

    return LLMConfig(
        provider=provider,
        endpoint=endpoint,
        api_key=api_key,
        primary_model=primary,
        fallback_model=fallback,
    )


def get_runtime_model_info() -> tuple[str, str]:
    """Return `(provider, model)` describing the currently configured LLM."""
    cfg = resolve_llm_config()
    if cfg:
        return cfg.provider, cfg.primary_model
    return "deterministic_fallback", os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


class LLMClient:
    """Async + sync client with deterministic temperature=0 and model fallback."""

    def __init__(self):
        self._async_client: Optional[httpx.AsyncClient] = None
        self._sync_client: Optional[httpx.Client] = None

    def _get_async_client(self, timeout: float) -> httpx.AsyncClient:
        if self._async_client is None or self._async_client.is_closed:
            self._async_client = httpx.AsyncClient(timeout=timeout)
        return self._async_client

    def _get_sync_client(self, timeout: float) -> httpx.Client:
        if self._sync_client is None or self._sync_client.is_closed:
            self._sync_client = httpx.Client(timeout=timeout)
        return self._sync_client

    def _build_request(
        self,
        cfg: LLMConfig,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
    ) -> tuple[str, dict[str, str], dict]:
        """Build URL, headers, and JSON body for the configured provider."""
        if cfg.provider == "anthropic":
            return (
                cfg.endpoint,
                {
                    "x-api-key": cfg.api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                {
                    "model": model,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                },
            )

        if cfg.provider == "gemini":
            url = f"{cfg.endpoint.rstrip('/')}/{model}:generateContent?key={cfg.api_key}"
            return (
                url,
                {"Content-Type": "application/json"},
                {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": 0.0, "maxOutputTokens": max_tokens},
                },
            )

        headers = {
            "Authorization": f"Bearer {cfg.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "vera-bot/2.0",
        }
        if cfg.provider == "openrouter":
            headers["HTTP-Referer"] = "https://magicpin.in"

        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        return cfg.endpoint, headers, body

    @staticmethod
    def _extract_text(provider: str, data: dict) -> str:
        if provider == "anthropic":
            return data["content"][0]["text"]
        if provider == "gemini":
            return data["candidates"][0]["content"]["parts"][0]["text"]
        return data["choices"][0]["message"]["content"]

    async def complete_async(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 800,
    ) -> Optional[str]:
        """Call primary model asynchronously, falling back cleanly on error."""
        cfg = resolve_llm_config()
        if not cfg:
            return None

        models = [cfg.primary_model]
        if cfg.fallback_model and cfg.fallback_model != cfg.primary_model:
            models.append(cfg.fallback_model)

        client = self._get_async_client(cfg.timeout_seconds)
        for model in models:
            url, headers, payload = self._build_request(cfg, model, system_prompt, user_prompt, max_tokens)
            for attempt in range(2):
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code == 429 and attempt == 0:
                        wait_s = min(float(resp.headers.get("retry-after", "2.0")), 4.0)
                        await asyncio.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    text = self._extract_text(cfg.provider, resp.json()).strip()
                    if text:
                        return text
                    break
                except Exception as exc:
                    logger.warning(f"Async LLM call failed ({cfg.provider}/{model}): {exc}")
                    break
        return None

    def complete_sync(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 800,
    ) -> Optional[str]:
        """Call primary model synchronously, falling back cleanly on error."""
        cfg = resolve_llm_config()
        if not cfg:
            return None

        models = [cfg.primary_model]
        if cfg.fallback_model and cfg.fallback_model != cfg.primary_model:
            models.append(cfg.fallback_model)

        client = self._get_sync_client(cfg.timeout_seconds)
        for model in models:
            url, headers, payload = self._build_request(cfg, model, system_prompt, user_prompt, max_tokens)
            for attempt in range(2):
                try:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 429 and attempt == 0:
                        wait_s = min(float(resp.headers.get("retry-after", "2.0")), 4.0)
                        time.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    text = self._extract_text(cfg.provider, resp.json()).strip()
                    if text:
                        return text
                    break
                except Exception as exc:
                    logger.warning(f"Sync LLM call failed ({cfg.provider}/{model}): {exc}")
                    break
        return None

    async def aclose(self) -> None:
        if self._async_client and not self._async_client.is_closed:
            await self._async_client.aclose()


_shared_llm_client = LLMClient()


def get_llm_client() -> LLMClient:
    """Return shared LLMClient instance."""
    return _shared_llm_client
