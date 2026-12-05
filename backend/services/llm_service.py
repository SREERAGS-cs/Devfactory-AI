from datetime import datetime
import os
import time
from dotenv import load_dotenv
from groq import APIConnectionError, APIError, APITimeoutError, Groq

load_dotenv()

DEFAULT_TIMEOUT = float(os.getenv("GROQ_TIMEOUT", "90"))

client = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
    timeout=DEFAULT_TIMEOUT,
)

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


class LLMTimeoutError(TimeoutError):
    """Raised when the Groq LLM request exceeds the configured timeout."""


class LLMAPIError(RuntimeError):
    """Raised when the Groq LLM API returns an error or connection failure."""


def _ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def generate_response(system_prompt, user_prompt, timeout=None):
    req_timeout = float(timeout) if timeout is not None else DEFAULT_TIMEOUT
    start = time.perf_counter()
    print(
        f"[{_ts()}] [LLM] Sending request to Groq (model={MODEL}, timeout={req_timeout:.0f}s)...",
        flush=True,
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            timeout=req_timeout,
        )
    except APITimeoutError as exc:
        elapsed = time.perf_counter() - start
        print(
            f"[{_ts()}] [LLM] Groq request TIMED OUT after {elapsed:.2f}s: {exc}",
            flush=True,
        )
        raise LLMTimeoutError(
            f"Groq request timed out after {elapsed:.1f}s (limit: {req_timeout:.0f}s)."
        ) from exc
    except (APIConnectionError, APIError) as exc:
        elapsed = time.perf_counter() - start
        print(
            f"[{_ts()}] [LLM] Groq API error after {elapsed:.2f}s: {exc}",
            flush=True,
        )
        raise LLMAPIError(f"Groq API error after {elapsed:.1f}s: {exc}") from exc

    elapsed = time.perf_counter() - start
    content = response.choices[0].message.content or ""
    if elapsed >= 15.0:
        print(
            f"[{_ts()}] [LLM] Slow Groq response received in {elapsed:.2f}s ({len(content)} chars).",
            flush=True,
        )
    else:
        print(
            f"[{_ts()}] [LLM] Response received from Groq in {elapsed:.2f}s ({len(content)} chars).",
            flush=True,
        )
    return content
