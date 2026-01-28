from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from openai import AzureOpenAI
from openai import APIConnectionError, APITimeoutError, RateLimitError

load_dotenv()


def _validate_endpoint(endpoint: str) -> None:
    # Helps catch common misconfigurations early (empty endpoint, missing https://, etc.)
    if not endpoint:
        raise RuntimeError("AZURE_OPENAI_ENDPOINT is missing/empty")

    u = urlparse(endpoint)
    if u.scheme not in ("http", "https") or not u.netloc:
        raise RuntimeError(
            f"AZURE_OPENAI_ENDPOINT invalid: {endpoint!r}. "
            f"Expected e.g. 'https://<resource>.openai.azure.com'"
        )


@dataclass
class AzureChatConfig:
    endpoint: str
    api_key: str
    api_version: str
    chat_deployment: str
    max_output_tokens: Optional[int] = None  # keep None unless you want to hard-cap

    @staticmethod
    def from_env() -> "AzureChatConfig":
        """
        Required env vars:
          AZURE_OPENAI_ENDPOINT
          AZURE_OPENAI_API_KEY
          AZURE_OPENAI_API_VERSION
          AZURE_OPENAI_CHAT_DEPLOYMENT
        Optional:
          AZURE_OPENAI_MAX_OUTPUT_TOKENS
          AZURE_OPENAI_TIMEOUT_SECONDS
        """
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
        api_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "").strip()
        chat_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "").strip()

        if not endpoint:
            raise RuntimeError("AZURE_OPENAI_ENDPOINT missing")
        if not api_key:
            raise RuntimeError("AZURE_OPENAI_API_KEY missing")
        if not api_version:
            raise RuntimeError("AZURE_OPENAI_API_VERSION missing")
        if not chat_deployment:
            raise RuntimeError("AZURE_OPENAI_CHAT_DEPLOYMENT missing")

        _validate_endpoint(endpoint)

        mot = os.getenv("AZURE_OPENAI_MAX_OUTPUT_TOKENS")
        max_output_tokens = int(mot) if mot and mot.isdigit() else None

        return AzureChatConfig(
            endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
            chat_deployment=chat_deployment,
            max_output_tokens=max_output_tokens,
        )


class AzureChatClient:
    """
    Small wrapper used by baseline RAG and judge.
    Adds:
      - sane timeouts
      - retries w/ exponential backoff for transient issues (rate limit, timeouts, connection)
    """

    def __init__(self, cfg: Optional[AzureChatConfig] = None):
        # IMPORTANT: cfg must be set before we use it anywhere
        self.cfg = cfg or AzureChatConfig.from_env()

        timeout_s = float(os.getenv("AZURE_OPENAI_TIMEOUT_SECONDS", "90"))
        http_client = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=min(30.0, timeout_s)))

        self.client = AzureOpenAI(
            api_key=self.cfg.api_key,
            api_version=self.cfg.api_version,
            azure_endpoint=self.cfg.endpoint,
            http_client=http_client,
        )

    def complete(
        self,
        *,
        system: str,
        user: str,
        extra_messages: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
        if extra_messages:
            messages.extend(extra_messages)
        messages.append({"role": "user", "content": user})

        kwargs: Dict[str, Any] = {
            "model": self.cfg.chat_deployment,  # Azure deployment name
            "messages": messages,
        }

        # Optional hard cap on output tokens
        if self.cfg.max_output_tokens is not None:
            # Some deployments expect max_tokens, others support max_output_tokens.
            # Keeping your existing name; change to "max_tokens" if your deployment requires it.
            kwargs["max_output_tokens"] = int(self.cfg.max_output_tokens)

        # Retry settings
        max_retries = int(os.getenv("AZURE_OPENAI_RETRIES", "4"))

        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                # NOTE: do NOT pass temperature here for Azure deployments that don't support it.
                resp = self.client.chat.completions.create(**kwargs)

                text = resp.choices[0].message.content if resp.choices else ""
                usage = getattr(resp, "usage", None)

                return {
                    "text": text or "",
                    "usage": usage.model_dump() if usage and hasattr(usage, "model_dump") else usage,
                }

            except (RateLimitError, APITimeoutError, APIConnectionError) as e:
                last_err = e
                if attempt == max_retries - 1:
                    break

                # exponential backoff + jitter
                sleep_s = (2 ** attempt) + random.random()
                time.sleep(sleep_s)

        # If we got here, retries are exhausted
        raise last_err if last_err is not None else RuntimeError("Unknown AzureOpenAI error")
