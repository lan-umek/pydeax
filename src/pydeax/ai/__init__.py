"""
AI assistance for DEA results.

Generates plain-language descriptions of result tables and figures via an
OpenAI-compatible LLM endpoint (works with OpenAI, Anthropic via OpenRouter,
local Ollama, vLLM, etc.).

Configure via env vars or pass arguments explicitly:

    PYDEAX_AI_API_KEY       - Bearer token
    PYDEAX_AI_BASE_URL      - default https://api.openai.com/v1
    PYDEAX_AI_MODEL         - default gpt-4o-mini
"""
from .client import chat_complete, chat_complete_vision, AISettings
from .describe import describe_table, describe_figure, describe_result, DEFAULT_PROMPTS

__all__ = ["chat_complete", "chat_complete_vision", "AISettings",
           "describe_table", "describe_figure", "describe_result",
           "DEFAULT_PROMPTS"]
from .advisors import (suggest_model, explain_peer,
                          describe_dataset, generate_yaml)

__all__ = list(set(__all__ + ["suggest_model", "explain_peer",
                                "describe_dataset", "generate_yaml"]))
