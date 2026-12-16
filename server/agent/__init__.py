"""The agent: loop, tools and model providers."""

from __future__ import annotations

import os

from ..config import Settings
from .base import ModelProvider
from .rule import RuleModel

__all__ = ["ModelProvider", "build_model"]


def build_model(settings: Settings) -> ModelProvider:
    if settings.agent_provider == "rule":
        return RuleModel()
    if settings.agent_provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("AGENT_PROVIDER=gemini needs the GEMINI_API_KEY environment variable.")
        from google import genai  # imported here so offline runs do not need the SDK

        from .gemini import GeminiModel

        return GeminiModel(genai.Client(api_key=api_key), settings.gemini_model)
    raise ValueError(f"Unknown AGENT_PROVIDER: {settings.agent_provider!r}. Use 'rule' or 'gemini'.")
