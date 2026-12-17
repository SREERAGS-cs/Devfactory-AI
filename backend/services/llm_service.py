from datetime import datetime
import math
import os
import time
from dotenv import load_dotenv
from groq import APIConnectionError, APIError, APITimeoutError, Groq, RateLimitError

load_dotenv()

DEFAULT_TIMEOUT = float(os.getenv("GROQ_TIMEOUT", "90"))
TPM_LIMIT = int(os.getenv("GROQ_TPM_LIMIT", "8000"))
RESPONSE_TOKEN_RESERVE = int(os.getenv("GROQ_RESPONSE_RESERVE", "2200"))
INPUT_TOKEN_BUDGET = int(
    os.getenv("GROQ_INPUT_TOKEN_BUDGET", str(max(1500, TPM_LIMIT - RESPONSE_TOKEN_RESERVE)))
)
MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "3"))
BASE_RETRY_DELAY = float(os.getenv("GROQ_RETRY_BASE_DELAY", "2.0"))

client = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
    timeout=DEFAULT_TIMEOUT,
)

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


class LLMTimeoutError(TimeoutError):
    """Raised when the Groq LLM request exceeds the configured timeout."""


class LLMAPIError(RuntimeError):
    """Raised when the Groq LLM API returns an error or connection failure."""


class LLMRateLimitError(LLMAPIError):
    """Raised when Groq rate/TPM limits are exceeded after retries are exhausted."""


def _ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def estimate_tokens(text: str) -> int:
    """Conservative token estimator (~3.5 chars/token for code & JSON)."""
    if not text:
        return 0
    return math.ceil(len(text) / 3.5)


def estimate_messages_tokens(system_prompt: str, user_prompt: str) -> int:
    """Estimate total input tokens for system + user chat messages."""
    return estimate_tokens(system_prompt) + estimate_tokens(user_prompt) + 12


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, RateLimitError):
        return True
    msg = str(exc).lower()
    return any(
        kw in msg
        for kw in ("rate_limit_exceeded", "rate limit", "tokens per min", "tpm", "429")
    )


def _fit_prompt_to_budget(system_prompt: str, user_prompt: str, max_input_tokens: int) -> str:
    """Trim user_prompt cleanly if estimated input tokens exceed max_input_tokens."""
    sys_tokens = estimate_tokens(system_prompt) + 12
    available_user_tokens = max(400, max_input_tokens - sys_tokens)
    current_user_tokens = estimate_tokens(user_prompt)
    if current_user_tokens <= available_user_tokens:
        return user_prompt

    max_chars = int(available_user_tokens * 3.5)
    head_len = int(max_chars * 0.65)
    tail_len = max(0, max_chars - head_len - 80)
    marker = "\n\n... [context trimmed to fit token budget] ...\n\n"
    trimmed = user_prompt[:head_len] + marker + (user_prompt[-tail_len:] if tail_len > 0 else "")
    print(
        f"[{_ts()}] [LLM BUDGET] Reduced user prompt from ~{current_user_tokens} "
        f"to ~{estimate_tokens(trimmed)} tokens (budget={max_input_tokens}).",
        flush=True,
    )
    return trimmed


def generate_response(system_prompt, user_prompt, timeout=None):
    req_timeout = float(timeout) if timeout is not None else DEFAULT_TIMEOUT
    current_budget = INPUT_TOKEN_BUDGET
    current_user_prompt = _fit_prompt_to_budget(system_prompt, user_prompt, current_budget)

    last_exc = None
    for attempt in range(MAX_RETRIES + 1):
        est_input = estimate_messages_tokens(system_prompt, current_user_prompt)
        max_output_tokens = min(
            RESPONSE_TOKEN_RESERVE,
            max(512, TPM_LIMIT - est_input),
        )
        start = time.perf_counter()
        print(
            f"[{_ts()}] [LLM] Sending request to Groq (model={MODEL}, "
            f"est_input_tokens={est_input}, max_tokens={max_output_tokens}, "
            f"attempt={attempt + 1}/{MAX_RETRIES + 1}, timeout={req_timeout:.0f}s)...",
            flush=True,
        )

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": current_user_prompt},
                ],
                temperature=0.3,
                max_tokens=max_output_tokens,
                timeout=req_timeout,
            )
            elapsed = time.perf_counter() - start
            content = response.choices[0].message.content or ""
            tag = "Slow Groq response received" if elapsed >= 15.0 else "Response received from Groq"
            print(
                f"[{_ts()}] [LLM] {tag} in {elapsed:.2f}s ({len(content)} chars).",
                flush=True,
            )
            return content

        except APITimeoutError as exc:
            elapsed = time.perf_counter() - start
            print(
                f"[{_ts()}] [LLM] Groq request TIMED OUT after {elapsed:.2f}s: {exc}",
                flush=True,
            )
            raise LLMTimeoutError(
                f"Groq request timed out after {elapsed:.1f}s (limit: {req_timeout:.0f}s)."
            ) from exc

        except (RateLimitError, APIConnectionError, APIError) as exc:
            elapsed = time.perf_counter() - start
            last_exc = exc
            if _is_rate_limit_error(exc):
                if attempt >= MAX_RETRIES:
                    print(
                        f"[{_ts()}] [LLM RATE LIMIT] Exhausted {MAX_RETRIES + 1} attempts "
                        f"(last_est_tokens={est_input}): {exc}",
                        flush=True,
                    )
                    raise LLMRateLimitError(
                        f"Groq rate/TPM limit exceeded after {MAX_RETRIES + 1} attempts "
                        f"(estimated {est_input} input tokens): {exc}"
                    ) from exc

                delay = BASE_RETRY_DELAY * (2 ** attempt)
                current_budget = max(1200, int(current_budget * 0.72))
                print(
                    f"[{_ts()}] [LLM RETRY] Rate/TPM limit hit after {elapsed:.2f}s. "
                    f"Retrying in {delay:.1f}s with reduced budget={current_budget} tokens "
                    f"(attempt {attempt + 2}/{MAX_RETRIES + 1})...",
                    flush=True,
                )
                time.sleep(delay)
                current_user_prompt = _fit_prompt_to_budget(
                    system_prompt, current_user_prompt, current_budget
                )
                continue

            print(
                f"[{_ts()}] [LLM] Groq API error after {elapsed:.2f}s: {exc}",
                flush=True,
            )
            raise LLMAPIError(f"Groq API error after {elapsed:.1f}s: {exc}") from exc

    raise LLMRateLimitError(f"Groq rate limit exceeded: {last_exc}")
