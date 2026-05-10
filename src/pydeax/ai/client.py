"""Universal OpenAI-compatible chat completion client."""
from __future__ import annotations
import os
import json
import base64
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import requests


@dataclass
class AISettings:
    """LLM endpoint configuration. Read from env vars by default."""
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    vision_model: str = "gpt-4o-mini"
    max_tokens: int = 800
    temperature: float = 0.3
    timeout: int = 60

    @classmethod
    def from_env(cls) -> "AISettings":
        return cls(
            api_key=os.getenv("PYDEAX_AI_API_KEY", ""),
            base_url=os.getenv("PYDEAX_AI_BASE_URL", "https://api.openai.com/v1"),
            model=os.getenv("PYDEAX_AI_MODEL", "gpt-4o-mini"),
            vision_model=os.getenv("PYDEAX_AI_VISION_MODEL",
                                    os.getenv("PYDEAX_AI_MODEL", "gpt-4o-mini")),
        )


def _post(payload: Dict[str, Any], settings: AISettings) -> Dict[str, Any]:
    if not settings.api_key:
        raise ValueError("API key missing. Set it in AI Settings or via the "
                          "PYDEAX_AI_API_KEY environment variable.")
    headers = {
        "Authorization": f"Bearer {settings.api_key}",
        "Content-Type": "application/json",
    }
    url = settings.base_url.rstrip("/") + "/chat/completions"
    r = requests.post(url, headers=headers, json=payload, timeout=settings.timeout)
    if r.status_code != 200:
        raise RuntimeError(f"LLM API error {r.status_code}: {r.text[:300]}")
    return r.json()


def chat_complete(prompt: str, *, settings: Optional[AISettings] = None,
                   system: str = "You are a helpful data analyst familiar "
                                 "with Data Envelopment Analysis.") -> str:
    """Send a text prompt to an OpenAI-compatible chat endpoint and return
    the model's reply (string)."""
    settings = settings or AISettings.from_env()
    payload = {
        "model": settings.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": settings.max_tokens,
        "temperature": settings.temperature,
    }
    out = _post(payload, settings)
    return out["choices"][0]["message"]["content"]


def chat_complete_vision(prompt: str, image_b64: str, *,
                          settings: Optional[AISettings] = None,
                          system: str = "You are a helpful data analyst "
                                         "familiar with Data Envelopment Analysis.") -> str:
    """Send a prompt + base64-PNG image to a vision-capable model
    (e.g. gpt-4o, claude-3.5-sonnet via OpenRouter)."""
    settings = settings or AISettings.from_env()
    payload = {
        "model": settings.vision_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",
             "content": [
                 {"type": "text", "text": prompt},
                 {"type": "image_url",
                  "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
             ]},
        ],
        "max_tokens": settings.max_tokens,
        "temperature": settings.temperature,
    }
    out = _post(payload, settings)
    return out["choices"][0]["message"]["content"]


__all__ = ["AISettings", "chat_complete", "chat_complete_vision"]
