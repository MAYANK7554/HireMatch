"""Thin wrapper around any OpenAI-compatible chat API.

Two things matter here:

1. `structured()` asks for JSON matching a Pydantic model, validates it, and
   if validation fails it sends the error back to the model and retries.
   LLMs sometimes return broken or incomplete JSON; this catches it.
2. `chat()` supports tool calling, which the agent uses.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .config import Settings, get_settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class LLMQuotaExceeded(LLMError):
    """A hard quota (e.g. a free tier's daily limit) is used up. Retrying now won't help."""


class LLMUnavailable(LLMError):
    """The service kept failing (outage, overload, timeouts). Paused briefly so callers fall back fast."""


# HTTP statuses worth retrying. Others (400 bad request, 401 bad key, 404 unknown model) fail at once.
_TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}
_TRANSIENT_WORDS = re.compile(r"\b(rate[ _-]?limit\w*|timed? ?out|timeout|temporarily|overloaded|unavailable|connection)\b")
_HARD_QUOTA_WORDS = re.compile(r"per ?day|insufficient_quota")
MAX_SHORT_WAIT = 60.0      # a 429 asking us to wait longer than this is treated as a hard quota
OUTAGE_PAUSE = 60.0        # after a call fails all its retries, skip the LLM this long (other calls fall back fast)
MAX_TIMEOUTS = 2           # a timed-out request is slow to fail: retry it only once
QUOTA_PAUSE_MAX = 1800.0   # after a hard quota, skip the LLM for at most this long, then try again
QUOTA_PAUSE_DEFAULT = 600.0


def _error_text(e: Exception) -> str:
    """Lower-cased error text. Some providers (e.g. Gemini) put the reason only in the body."""
    body = getattr(e, "body", None)
    return f"{e} {json.dumps(body, default=str) if body is not None else ''}".lower()


def _retry_after(e: Exception, msg: str) -> float | None:
    """Seconds the provider asked us to wait, if it said."""
    m = re.search(r'"retrydelay":\s*"(\d+(?:\.\d+)?)s"', msg)  # Gemini
    if m:
        return float(m.group(1))
    resp = getattr(e, "response", None)
    headers = getattr(resp, "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def extract_json(text: str) -> Any:
    """Pull a JSON object out of a model reply (handles ```json fences and chatter)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


class LLMClient:
    def __init__(self, settings: Settings | None = None, client: Any = None):
        self.settings = settings or get_settings()
        if client is not None:
            self._client = client
        else:
            if not self.settings.llm_enabled:
                raise LLMError("LLM not configured: set LLM_API_KEY and LLM_MODEL (see .env.example)")
            from openai import OpenAI

            # max_retries=0: we retry ourselves in chat(); stacking both multiplies the wait.
            self._client = OpenAI(base_url=self.settings.llm_base_url, api_key=self.settings.llm_api_key,
                                  timeout=self.settings.llm_timeout, max_retries=0)
        self.model = self.settings.llm_model or "test-model"
        self._json_mode_supported = True
        self._reasoning_supported = True
        self._paused_until = 0.0          # set after a hard quota or an outage: calls fail fast until then
        self._pause_error: type[LLMError] = LLMError
        self._pause_reason = ""

    def _pause(self, seconds: float, error: type[LLMError], reason: str) -> LLMError:
        self._paused_until = time.time() + seconds
        self._pause_error, self._pause_reason = error, reason
        log.warning(reason)
        return error(reason)

    def _check_paused(self) -> None:
        if time.time() < self._paused_until:
            raise self._pause_error(self._pause_reason)

    # -- low level ---------------------------------------------------------
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        json_mode: bool = False,
        temperature: float = 0.0,
        max_attempts: int = 4,
    ):
        """One chat completion. Retries short rate limits / transient errors with backoff.

        A hard quota (daily limit, no credit) is not retried, and a call that fails all its retries
        (outage, overload) ends the same way: the client pauses itself for a while and every call
        fails fast, so callers drop to their rule-based fallbacks instead of making the user wait.
        """
        self._check_paused()
        # LLM_TIMEOUT bounds the whole call, retries included, so a user never waits longer than that.
        deadline = time.monotonic() + self.settings.llm_timeout
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature}
        if self.settings.llm_reasoning_effort and self._reasoning_supported:
            kwargs["reasoning_effort"] = self.settings.llm_reasoning_effort
        if tools:
            kwargs["tools"] = tools
        if json_mode and self._json_mode_supported:
            kwargs["response_format"] = {"type": "json_object"}

        delay = 2.0
        attempt = timeouts = 0
        while True:
            attempt += 1
            self._check_paused()  # another call (e.g. a parallel explanation) may have hit a quota or outage
            remaining = deadline - time.monotonic()
            try:
                resp = self._client.chat.completions.create(**kwargs, timeout=max(remaining, 1.0))
                return resp.choices[0].message
            except Exception as e:  # noqa: BLE001 - provider SDKs raise many types
                msg = _error_text(e)
                status = getattr(e, "status_code", None)
                # Optional features the provider rejects: drop them and try again (doesn't use up an attempt).
                if status == 400 and "response_format" in msg and "response_format" in kwargs:
                    log.info("JSON mode not supported by provider; continuing without it")
                    self._json_mode_supported = False
                    kwargs.pop("response_format")
                    attempt -= 1
                    continue
                if status == 400 and "reasoning" in msg and "reasoning_effort" in kwargs:
                    log.info("reasoning_effort not supported by this model; continuing without it")
                    self._reasoning_supported = False
                    kwargs.pop("reasoning_effort")
                    attempt -= 1
                    continue
                wait = _retry_after(e, msg)
                if status == 429 and (_HARD_QUOTA_WORDS.search(msg) or (wait or 0) > MAX_SHORT_WAIT):
                    pause = min(wait or QUOTA_PAUSE_DEFAULT, QUOTA_PAUSE_MAX)
                    raise self._pause(pause, LLMQuotaExceeded,
                                      f"LLM quota used up for {self.model}; using rule-based fallbacks for the next "
                                      f"{pause / 60:.0f} min. Provider said: {str(e)[:200]}") from e
                transient = status in _TRANSIENT_STATUS if status is not None else bool(_TRANSIENT_WORDS.search(msg))
                if status in (408, 504) or (status is None and re.search(r"timed? ?out|timeout", msg)):
                    timeouts += 1
                sleep_for = min(wait, MAX_SHORT_WAIT) if wait else delay
                out_of_time = time.monotonic() + sleep_for + 1.0 > deadline
                if transient and (attempt >= max_attempts or timeouts >= MAX_TIMEOUTS or out_of_time):
                    raise self._pause(OUTAGE_PAUSE, LLMUnavailable,
                                      f"LLM service not responding ({self.model}: {str(e)[:150]}); using rule-based "
                                      f"fallbacks for the next {OUTAGE_PAUSE:.0f}s.") from e
                if transient:
                    log.warning("LLM call failed (%s); retrying in %.0fs", str(e)[:200], sleep_for)
                    time.sleep(sleep_for)
                    delay *= 2
                    continue
                raise LLMError(f"LLM call failed: {str(e)[:500]}") from e

    # -- structured output -------------------------------------------------
    def structured(self, system: str, user: str, schema: type[T], retries: int = 2) -> T:
        """Get a validated Pydantic object back from the model."""
        schema_json = json.dumps(schema.model_json_schema(), indent=None)
        messages = [
            {
                "role": "system",
                "content": f"{system}\n\nReply with ONE JSON object only, no prose. "
                f"It must match this JSON schema:\n{schema_json}",
            },
            {"role": "user", "content": user},
        ]
        last_err: Exception | None = None
        for _ in range(retries + 1):
            msg = self.chat(messages, json_mode=True)
            content = msg.content or ""
            try:
                return schema.model_validate(extract_json(content))
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                # Show the model its mistake and ask again.
                messages += [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"That was not valid. Error: {str(e)[:800]}\nReturn the corrected JSON object only.",
                    },
                ]
        raise LLMError(f"Model did not return valid {schema.__name__} JSON: {last_err}")

    def text(self, system: str, user: str, temperature: float = 0.2) -> str:
        msg = self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=temperature)
        return (msg.content or "").strip()


def get_llm(settings: Settings | None = None) -> LLMClient | None:
    """Return a client if an LLM is configured, else None (callers fall back to rules)."""
    settings = settings or get_settings()
    if not settings.llm_enabled:
        return None
    return LLMClient(settings)
