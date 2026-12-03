"""
Central LLM provider for Hospital-OS.

Every agent gets its chat model from here, so switching provider or model is a
one-file change. Backed by Google Gemini.

Environment:
  GEMINI_API_KEY (or GOOGLE_API_KEY)  API key for the Gemini Developer API
  GEMINI_MODEL                        text/tool model   (default gemini-3.5-flash)
  GEMINI_LIVE_MODEL                   realtime voice    (default gemini-3.1-flash-live-preview)
"""

import os
import logging
from typing import Optional

from dotenv import load_dotenv

load_dotenv(override=True)
logger = logging.getLogger("llm_provider")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
GEMINI_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.1-flash-live-preview")


def get_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    return key.strip().strip('"').strip("'")


def model_label() -> str:
    return f"Gemini ({GEMINI_MODEL})"


class _TextLLM:
    """Wraps ChatGoogleGenerativeAI so `.invoke(...).content` is always a str.

    Gemini 3 models can return content as a list of blocks; the agents in this
    repo were written against string content, so we normalise here.
    """

    def __init__(self, model):
        self._model = model

    def invoke(self, messages, **kwargs):
        res = self._model.invoke(messages, **kwargs)
        if not isinstance(res.content, str):
            res.content = res.text
        return res


def get_llm(temperature: float = 0.1, max_tokens: Optional[int] = None):
    """Return a LangChain-compatible chat model, or None when no key is set."""
    key = get_api_key()
    if not key:
        logger.warning("GEMINI_API_KEY not set — LLM features fall back to rule-based output")
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI

    kwargs = dict(model=GEMINI_MODEL, temperature=temperature, api_key=key, max_retries=2)
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    return _TextLLM(ChatGoogleGenerativeAI(**kwargs))


def require_llm(temperature: float = 0.1, max_tokens: Optional[int] = None):
    llm = get_llm(temperature, max_tokens)
    if llm is None:
        raise ValueError("GEMINI_API_KEY not found in environment variables")
    return llm


_client = None


def get_genai_client():
    """Shared google-genai client (used by the Agentic Studio and Live voice)."""
    global _client
    if _client is None:
        key = get_api_key()
        if not key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        from google import genai
        _client = genai.Client(api_key=key)
    return _client
