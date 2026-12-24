"""
File: TechMate/app/utils/llm_router.py

Description:
Resilient LLM factory for TechMate agents.
Primary: Gemini. Fallback: OpenRouter free models.
CallTimer prints how long each model call takes.
"""

import re
import time

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

from app.config import (
    OPENROUTER_API_KEY,
    GEMINI_API_KEY,
    PRIMARY_MODEL,
)


# ============================================================
# CALL TIMER
# ============================================================

class CallTimer(BaseCallbackHandler):

    def __init__(self, name):
        self.name = name
        self.starts = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.starts[run_id] = time.time()
        print(f"[TIMER] {time.strftime('%H:%M:%S')} {self.name} started", flush=True)

    def on_llm_end(self, response, *, run_id, **kwargs):
        took = time.time() - self.starts.pop(run_id, time.time())
        print(f"[TIMER] {self.name} finished in {took:.1f}s", flush=True)

    def on_llm_error(self, error, *, run_id, **kwargs):
        took = time.time() - self.starts.pop(run_id, time.time())
        print(f"[TIMER] {self.name} failed after {took:.1f}s: {str(error)[:150]}", flush=True)


# ============================================================
# PRIMARY LLM FACTORY (GEMINI)
# ============================================================

def get_resilient_llm(temperature: float = 0.2):
    """Primary LLM (Gemini)."""

    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY must be set in the environment variables.")

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GEMINI_API_KEY,
        temperature=temperature,
        max_retries=1,
        callbacks=[CallTimer("Gemini-Lite")],
    )


# ============================================================
# FALLBACK LLM FACTORY (OPENROUTER)
# ============================================================

def get_fallback_llm(temperature: float = 0.2):
    """Fallback LLM on OpenRouter (not the Gemini API key)."""

    if not OPENROUTER_API_KEY:
        return None

    return ChatOpenAI(
        model="nvidia/nemotron-3.5-lightning:free",
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=temperature,
        max_retries=1,
        callbacks=[CallTimer("OpenRouter")],
        extra_body={"models": ["google/gemma-4-31b-it:free"]},
    )


# ============================================================
# RETRYABLE ERROR DETECTION
# ============================================================

_STATUS_CODE_RE = re.compile(r"\b(429|502|503)\b")


def is_rate_limit_error(error: Exception) -> bool:
    """
    True if the error is worth retrying on the fallback provider:
    rate limits, quota, overloaded upstream, empty structured output.
    """

    text = str(error).lower()

    return (
        bool(_STATUS_CODE_RE.search(text))
        or "rate limit" in text
        or "rate_limit" in text
        or "resource_exhausted" in text
        or "quota" in text
        or "free-models-per-day" in text
        or "does not have a 'parsed' field" in text
        or "finish_reason': 'error'" in text
        or 'finish_reason": "error"' in text
        or "overloaded" in text
        or "upstream error" in text
        or "service unavailable" in text
    )


is_retryable_provider_error = is_rate_limit_error


# ============================================================
# CIRCUIT BREAKER (skip a quota-exhausted primary for a while)
# ============================================================

_PRIMARY_BLOCKED_UNTIL = 0.0


def _is_quota_error(error: Exception) -> bool:
    """429 / quota style errors."""

    text = str(error).lower()

    return (
        bool(re.search(r"\b429\b", text))
        or "rate limit" in text
        or "rate_limit" in text
        or "quota" in text
        or "free-models-per-day" in text
        or "resource_exhausted" in text
    )


def _mark_primary_blocked(error: Exception) -> None:

    global _PRIMARY_BLOCKED_UNTIL

    text = str(error).lower()

    # Daily quota: 30 minutes. Short-term rate limit: 60 seconds.
    seconds = 1800 if "per-day" in text or "daily" in text else 60

    _PRIMARY_BLOCKED_UNTIL = time.time() + seconds

    print(
        f"Primary LLM paused for {seconds}s "
        "(quota/rate limit); using fallback provider directly."
    )


def _primary_is_blocked() -> bool:

    return time.time() < _PRIMARY_BLOCKED_UNTIL


# ============================================================
# INVOKE WITH CROSS-PROVIDER FALLBACK
# ============================================================

def invoke_with_fallback(primary, fallback, *args, **kwargs):
    """
    Call primary.invoke(). Falls back once when the primary raises a
    retryable error or returns None.
    """

    if fallback is not None and _primary_is_blocked():
        return fallback.invoke(*args, **kwargs)

    try:

        result = primary.invoke(*args, **kwargs)

        if result is not None:
            return result

        print("Primary LLM returned None; trying fallback provider.")

    except Exception as e:

        if fallback is None or not is_rate_limit_error(e):
            raise

        if _is_quota_error(e):
            _mark_primary_blocked(e)

        print(
            "Primary LLM failed, falling back to secondary "
            f"provider: {str(e)[:200]}"
        )

    if fallback is None:
        return None

    result = fallback.invoke(*args, **kwargs)

    print("Answered by fallback model (OpenRouter).")

    return result


# ============================================================
# STREAM WITH CROSS-PROVIDER FALLBACK
# ============================================================

def stream_with_fallback(primary, fallback, *args, **kwargs):
    """
    Stream from primary. Falls back only if it fails with a retryable
    error before any chunk was yielded.
    """

    if fallback is not None and _primary_is_blocked():
        yield from fallback.stream(*args, **kwargs)
        return

    yielded_any = False

    try:

        for chunk in primary.stream(*args, **kwargs):
            yielded_any = True
            yield chunk

    except Exception as e:

        if yielded_any or fallback is None or not is_rate_limit_error(e):
            raise

        if _is_quota_error(e):
            _mark_primary_blocked(e)

        print(
            "Primary LLM failed before generation started, "
            f"falling back to secondary provider: {str(e)[:200]}"
        )

        yield from fallback.stream(*args, **kwargs)