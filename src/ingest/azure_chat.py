from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import AzureOpenAI

from pathlib import Path
load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env")



@dataclass
class AzureChatConfig:
    endpoint: str
    api_key: str
    api_version: str
    chat_deployment: str
    temperature: float = 1

    @staticmethod
    def from_env() -> "AzureChatConfig":
        return AzureChatConfig(
            endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"),
            chat_deployment=os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"],
        )


class AzureChatClient:
    def __init__(self, cfg: Optional[AzureChatConfig] = None):
        self.cfg = cfg or AzureChatConfig.from_env()
        self.client = AzureOpenAI(
            api_key=self.cfg.api_key,
            api_version=self.cfg.api_version,
            azure_endpoint=self.cfg.endpoint,
        )

    def chat(self, messages: List[Dict[str, str]], *, temperature: Optional[float] = None) -> str:
        resp = self.client.chat.completions.create(
            model=self.cfg.chat_deployment,
            messages=messages,
            temperature=self.cfg.temperature if temperature is None else temperature,
        )
        return resp.choices[0].message.content or ""
