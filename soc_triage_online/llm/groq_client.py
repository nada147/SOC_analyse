"""
Thin wrapper around the Groq chat-completions API: client setup, API key validation, and a
call_groq() helper that logs remaining rate-limit quota on every call and raises a clear error
on HTTP 429. Knows nothing about alerts, tools, or the investigation domain -- see
soc_triage_online.graph.nodes for that.
"""

import logging
import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# NOTE: llama-3.3-70b-versatile has been retired from Groq's catalog (confirmed via
# client.models.list() -- no longer listed, 404s on call). Replaced with openai/gpt-oss-20b,
# confirmed available on the free tier and confirmed to support tool-use.
MODEL_NAME = "openai/gpt-oss-20b"

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is not set. Get a free key at https://console.groq.com (no credit card "
        "required) and add it to a .env file at the repo root, e.g.:\nGROQ_API_KEY=gsk_..."
    )

_client = Groq(api_key=GROQ_API_KEY)


def _log_rate_limit_headers(headers):
    """
    Log Groq's rate-limit headers after every call, so quota exhaustion is visible in advance
    instead of being discovered via a 429. Groq returns these on every response (2xx or not):
    x-ratelimit-remaining-requests / -tokens, and x-ratelimit-reset-requests / -tokens (a
    duration until that counter resets, e.g. "1m26.4s").
    """
    remaining_requests = headers.get("x-ratelimit-remaining-requests")
    remaining_tokens = headers.get("x-ratelimit-remaining-tokens")
    reset_requests = headers.get("x-ratelimit-reset-requests")
    reset_tokens = headers.get("x-ratelimit-reset-tokens")
    logger.info(
        "Groq quota -- remaining requests: %s (resets in %s), remaining tokens: %s (resets in %s)",
        remaining_requests, reset_requests, remaining_tokens, reset_tokens,
    )
    # Low-remaining warning so a long run gives you a heads-up before hitting a hard 429.
    try:
        if remaining_requests is not None and int(remaining_requests) <= 2:
            logger.warning("Groq request quota is nearly exhausted (%s left) -- expect a 429 soon.",
                            remaining_requests)
        if remaining_tokens is not None and int(remaining_tokens) <= 500:
            logger.warning("Groq token quota is nearly exhausted (%s left) -- expect a 429 soon.",
                            remaining_tokens)
    except ValueError:
        pass


def call_groq(messages, tools=None):
    """
    Call the Groq chat completion API, logging quota headers and surfacing a clear message on
    rate limiting (HTTP 429).

    :param messages: OpenAI/Groq-format message list
    :param tools: OpenAI/Groq-format tool schema list, or None to disable tool-use for this call
    :return: the parsed ChatCompletion response (same object `client.chat.completions.create`
        would return)
    """
    try:
        kwargs = {"model": MODEL_NAME, "messages": messages}
        if tools is not None:
            kwargs["tools"] = tools
        raw_response = _client.chat.completions.with_raw_response.create(**kwargs)
        _log_rate_limit_headers(raw_response.headers)
        return raw_response.parse()
    except Exception as exc:
        message_text = str(exc)
        if "429" in message_text or "rate_limit" in message_text.lower():
            logger.error(
                "Groq rate limit hit (free tier: ~30 req/min, ~14 400/day). Wait a moment "
                "before retrying. Original error: %s", message_text,
            )
            raise RuntimeError("Groq rate limit exceeded (HTTP 429). See logs above.") from exc
        raise
