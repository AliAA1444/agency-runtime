"""Token-counted LLM client wrapper.

This is the single allowed entry point for all LLM calls in the system.
Direct use of `openai.AsyncOpenAI` (or any other provider SDK) anywhere
outside this module is a bug; CI should grep for it.

Routing (per project preamble 2026-05-06):
- workhorse  → DeepSeek API (`deepseek-chat`)
- supervisor → Moonshot AI / Kimi API (`kimi-k2-0905-preview`)
- director   → Moonshot AI / Kimi API (`kimi-k2-0905-preview`)

Both providers expose OpenAI-compatible HTTP endpoints, so the `openai`
package is used uniformly. The `anthropic` package is intentionally not
imported anywhere in this codebase.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Literal, TypeVar, cast

import tiktoken
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .circuit_breakers import ShiftBudget, TokenBudget
from .config import (
    MODEL_ROUTING,
    PROVIDER_BASE_URLS,
    ROLE_TO_PROVIDER,
    Settings,
)
from .exceptions import BudgetExceeded, SchemaValidationFailure

log = logging.getLogger(__name__)

Role = Literal["workhorse", "supervisor", "director"]
T = TypeVar("T", bound=BaseModel)

# tiktoken's cl100k_base is OpenAI's tokenizer; DeepSeek and Kimi use their
# own. We use cl100k_base as a close-enough proxy for pre-flight estimation
# only — the post-flight `usage` field returned by the provider is the
# authoritative count for budget recording.
_ENCODER = tiktoken.get_encoding("cl100k_base")

# Pre-flight safety margin applied to input-token estimates to absorb
# tokenizer drift between cl100k_base and the provider's actual tokenizer.
_INPUT_ESTIMATE_SAFETY_MARGIN = 1.2

_TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
)

# Schema-validation retry observability. Process-level counters keyed by model ID.
# The window resets when _RETRY_WINDOW_SECONDS elapses; the warning fires once per
# window per model when the count exceeds _RETRY_WARNING_THRESHOLD. This is
# observability only — it never changes which calls succeed or fail.
_validation_retry_counter: dict[str, int] = {}
_validation_retry_window_start: dict[str, float] = {}
_RETRY_WARNING_THRESHOLD = 5
_RETRY_WINDOW_SECONDS = 15 * 60


def _reset_retry_tracking() -> None:
    """Reset counters and windows. Exposed for tests that need clean state."""
    _validation_retry_counter.clear()
    _validation_retry_window_start.clear()


def _record_validation_retry(model_id: str) -> None:
    """Increment retry counter for model_id; emit a rate-limited WARNING at threshold."""
    now = time.monotonic()
    window_start = _validation_retry_window_start.get(model_id)
    if window_start is None or now - window_start > _RETRY_WINDOW_SECONDS:
        _validation_retry_window_start[model_id] = now
        _validation_retry_counter[model_id] = 0
    _validation_retry_counter[model_id] = _validation_retry_counter.get(model_id, 0) + 1
    count = _validation_retry_counter[model_id]
    if count >= _RETRY_WARNING_THRESHOLD:
        log.warning(
            "llm.schema_validation_retries_elevated — model=%s count=%d window_minutes=%d"
            " — possible model regression",
            model_id,
            count,
            _RETRY_WINDOW_SECONDS // 60,
        )
        # Reset after warning so it fires at most once per window.
        _validation_retry_counter[model_id] = 0
        _validation_retry_window_start[model_id] = now


def _count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))


def _truncate_middle(text: str, max_tokens: int) -> str:
    """Truncate `text` to at most `max_tokens` by removing the middle.

    Preserves the head and tail of the original. Inserts a marker between
    the kept halves so downstream readers (and the model) can see that a
    redaction occurred.
    """
    tokens = _ENCODER.encode(text)
    if len(tokens) <= max_tokens:
        return text
    marker = "\n\n[... truncated ...]\n\n"
    marker_tokens = len(_ENCODER.encode(marker))
    if max_tokens <= marker_tokens:
        return marker[: max(1, max_tokens)]
    keep_total = max_tokens - marker_tokens
    keep_start = keep_total // 2
    keep_end = keep_total - keep_start
    head = _ENCODER.decode(tokens[:keep_start])
    tail = _ENCODER.decode(tokens[-keep_end:]) if keep_end > 0 else ""
    result = head + marker + tail
    # Boundary effects can shift the count by a few tokens after re-encoding.
    final = _ENCODER.encode(result)
    if len(final) > max_tokens:
        result = _ENCODER.decode(final[:max_tokens])
    return result


class TokenCountedLLM:
    """The single allowed entry point for LLM calls.

    Performs pre-flight budget checks (refusing the call without spending)
    and post-flight token recording against both the per-task and per-shift
    budgets. Provides JSON-schema-validated structured output via Pydantic
    with a single retry on validation failure.
    """

    def __init__(
        self,
        role: Role,
        token_budget: TokenBudget,
        shift_budget: ShiftBudget,
        settings: Settings | None = None,
    ) -> None:
        self.role: Role = role
        self._token_budget = token_budget
        self._shift_budget = shift_budget
        self._settings = settings or Settings()
        self._provider = ROLE_TO_PROVIDER[role]
        self._model = MODEL_ROUTING[role]
        self._client: AsyncOpenAI = self._build_client()

    def _build_client(self) -> AsyncOpenAI:
        base_url = PROVIDER_BASE_URLS[self._provider]
        api_key_attr = f"{self._provider}_api_key"
        raw_key = getattr(self._settings, api_key_attr, "")
        # AsyncOpenAI requires a non-empty api_key at construction. In test
        # environments a placeholder is acceptable since the network client
        # is replaced with a mock before any call is dispatched.
        api_key = raw_key or "placeholder-replaced-in-tests"
        return AsyncOpenAI(api_key=api_key, base_url=base_url)

    async def complete(
        self,
        system: str,
        user: str,
        *,
        schema: type[BaseModel] | None = None,
        max_input_tokens: int = 1500,
        max_output_tokens: int = 500,
        temperature: float = 0.0,
    ) -> tuple[str | BaseModel, int]:
        """Make an LLM call subject to budget pre-flight and schema validation.

        Returns (output, tokens_consumed). Raises BudgetExceeded before
        making any network call if either the per-task or per-shift budget
        could not cover the worst-case spend (estimated input + max output).
        """
        user = self._truncate_if_needed(system, user, max_input_tokens)
        est_input = _count_tokens(system) + _count_tokens(user)
        est_input_padded = int(est_input * _INPUT_ESTIMATE_SAFETY_MARGIN)
        worst_case = est_input_padded + max_output_tokens

        if not self._token_budget.can_spend(worst_case):
            raise BudgetExceeded(
                f"task budget cannot cover this call "
                f"(worst_case={worst_case}, remaining={self._token_budget.remaining})"
            )
        if not await self._shift_budget.can_accept_new_task(worst_case):
            raise BudgetExceeded(
                f"shift budget cannot cover this call (worst_case={worst_case})"
            )

        if schema is not None:
            obj, used = await self._complete_with_schema(
                system, user, schema, max_output_tokens, temperature
            )
            return obj, used
        text, used = await self._complete_text(system, user, max_output_tokens, temperature)
        return text, used

    def _truncate_if_needed(self, system: str, user: str, max_input_tokens: int) -> str:
        total = _count_tokens(system) + _count_tokens(user)
        if total <= max_input_tokens:
            return user
        log.warning(
            "input exceeds max_input_tokens; truncating user message from middle "
            "(total=%d, max=%d)",
            total,
            max_input_tokens,
        )
        budget_for_user = max_input_tokens - _count_tokens(system)
        if budget_for_user <= 0:
            raise ValueError("system prompt alone exceeds max_input_tokens")
        return _truncate_middle(user, budget_for_user)

    @retry(
        retry=retry_if_exception_type(_TRANSIENT_ERRORS),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    async def _raw_chat(
        self,
        messages: list[dict[str, str]],
        max_output_tokens: int,
        temperature: float,
        response_format: dict[str, Any] | None = None,
    ) -> tuple[str, int]:
        typed_messages = cast(list[ChatCompletionMessageParam], messages)
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": typed_messages,
            "max_tokens": max_output_tokens,
            "temperature": temperature,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        resp = await self._client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ""
        usage = resp.usage
        tokens_used = (usage.prompt_tokens + usage.completion_tokens) if usage else 0
        return content, tokens_used

    async def _complete_text(
        self,
        system: str,
        user: str,
        max_output_tokens: int,
        temperature: float,
    ) -> tuple[str, int]:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        content, tokens_used = await self._raw_chat(messages, max_output_tokens, temperature)
        await self._record_consumption(tokens_used)
        return content, tokens_used

    async def _complete_with_schema(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
        max_output_tokens: int,
        temperature: float,
    ) -> tuple[BaseModel, int]:
        schema_json = schema.model_json_schema()
        schema_instructions = (
            "\n\nRespond with valid JSON matching this schema:\n"
            + json.dumps(schema_json, separators=(",", ":"))
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system + schema_instructions},
            {"role": "user", "content": user},
        ]
        response_format: dict[str, Any] = {"type": "json_object"}

        content, tokens_first = await self._raw_chat(
            messages, max_output_tokens, temperature, response_format=response_format
        )
        total_tokens = tokens_first

        first_error: ValidationError | None = None
        try:
            obj = schema.model_validate_json(content)
        except ValidationError as e:
            log.warning("schema validation failed on first attempt: %s", e)
            first_error = e
        else:
            await self._record_consumption(total_tokens)
            return obj, total_tokens

        _record_validation_retry(self._model)

        retry_messages: list[dict[str, str]] = [
            *messages,
            {"role": "assistant", "content": content},
            {
                "role": "user",
                "content": (
                    "Your previous output failed validation. Errors:\n"
                    f"{first_error}\n\n"
                    "Return only valid JSON matching the schema. No prose, no fences."
                ),
            },
        ]
        content2, tokens_second = await self._raw_chat(
            retry_messages, max_output_tokens, temperature, response_format=response_format
        )
        total_tokens += tokens_second

        try:
            obj = schema.model_validate_json(content2)
        except ValidationError as e2:
            await self._record_consumption(total_tokens)
            raise SchemaValidationFailure(
                f"schema validation failed after retry: {e2}"
            ) from e2
        await self._record_consumption(total_tokens)
        return obj, total_tokens

    async def _record_consumption(self, tokens: int) -> None:
        self._token_budget.record(tokens)
        await self._shift_budget.record_consumption(tokens)
