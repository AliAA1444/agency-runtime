"""Tests for the token-counted LLM wrapper."""
from __future__ import annotations

import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import tiktoken
from pydantic import BaseModel

from agency.circuit_breakers import InMemoryShiftBudget, TokenBudget
from agency.exceptions import BudgetExceeded, SchemaValidationFailure
from agency.llm import (
    _RETRY_WARNING_THRESHOLD,
    _RETRY_WINDOW_SECONDS,
    TokenCountedLLM,
    _reset_retry_tracking,
    _validation_retry_counter,
)


class _Schema(BaseModel):
    field: str
    count: int


def _mock_response(
    content: str, prompt_tokens: int = 100, completion_tokens: int = 50
) -> MagicMock:
    """Build a mock chat completion response shaped like openai's ChatCompletion."""
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    usage = MagicMock()
    usage.prompt_tokens = prompt_tokens
    usage.completion_tokens = completion_tokens
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = usage
    return resp


@pytest.fixture
def llm(task_budget: TokenBudget, shift_budget: InMemoryShiftBudget) -> TokenCountedLLM:
    """A TokenCountedLLM with its network client replaced by a MagicMock."""
    instance = TokenCountedLLM(
        role="workhorse",
        token_budget=task_budget,
        shift_budget=shift_budget,
    )
    fake_client = MagicMock()
    fake_client.chat.completions.create = AsyncMock()
    instance._client = fake_client  # type: ignore[assignment]
    return instance


class TestTextCompletion:
    @pytest.mark.asyncio
    async def test_records_actual_tokens_to_both_budgets(
        self,
        llm: TokenCountedLLM,
        task_budget: TokenBudget,
        shift_budget: InMemoryShiftBudget,
    ) -> None:
        llm._client.chat.completions.create.return_value = _mock_response(  # type: ignore[attr-defined]
            "hello world", prompt_tokens=10, completion_tokens=5
        )
        output, tokens = await llm.complete(system="sys", user="usr")
        assert output == "hello world"
        assert tokens == 15
        assert task_budget.consumed == 15
        assert await shift_budget._read_consumed() == 15


class TestPreflightBudgetChecks:
    @pytest.mark.asyncio
    async def test_rejects_when_task_budget_too_small(
        self, llm: TokenCountedLLM
    ) -> None:
        with pytest.raises(BudgetExceeded):
            await llm.complete(system="sys", user="usr", max_output_tokens=50_000)
        llm._client.chat.completions.create.assert_not_called()  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_rejects_when_shift_budget_too_small(
        self, llm: TokenCountedLLM
    ) -> None:
        llm._shift_budget = InMemoryShiftBudget(limit=10)
        with pytest.raises(BudgetExceeded):
            await llm.complete(system="sys", user="usr", max_output_tokens=100)
        llm._client.chat.completions.create.assert_not_called()  # type: ignore[attr-defined]


class TestSchemaValidation:
    @pytest.mark.asyncio
    async def test_retry_succeeds(self, llm: TokenCountedLLM) -> None:
        invalid = _mock_response('{"field": "x"}', prompt_tokens=20, completion_tokens=10)
        valid = _mock_response(
            '{"field":"x","count":3}', prompt_tokens=25, completion_tokens=12
        )
        llm._client.chat.completions.create.side_effect = [invalid, valid]  # type: ignore[attr-defined]
        output, tokens = await llm.complete(
            system="sys", user="usr", schema=_Schema, max_output_tokens=200
        )
        assert isinstance(output, _Schema)
        assert output.field == "x"
        assert output.count == 3
        assert tokens == 30 + 37
        assert llm._client.chat.completions.create.call_count == 2  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_raises_after_second_failure(self, llm: TokenCountedLLM) -> None:
        invalid1 = _mock_response('{"field": "x"}', prompt_tokens=20, completion_tokens=10)
        invalid2 = _mock_response(
            '{"field": "y"}', prompt_tokens=20, completion_tokens=10
        )
        llm._client.chat.completions.create.side_effect = [invalid1, invalid2]  # type: ignore[attr-defined]
        with pytest.raises(SchemaValidationFailure):
            await llm.complete(
                system="sys", user="usr", schema=_Schema, max_output_tokens=200
            )
        assert llm._client.chat.completions.create.call_count == 2  # type: ignore[attr-defined]


class TestTruncation:
    @pytest.mark.asyncio
    async def test_truncates_user_when_input_exceeds_max(
        self, llm: TokenCountedLLM
    ) -> None:
        long_user = " ".join(["word"] * 5000)  # ~5000 tokens
        llm._client.chat.completions.create.return_value = _mock_response(  # type: ignore[attr-defined]
            "ok", prompt_tokens=100, completion_tokens=10
        )
        output, _ = await llm.complete(
            system="sys",
            user=long_user,
            max_input_tokens=200,
            max_output_tokens=50,
        )
        assert output == "ok"
        # Inspect what was actually sent to the API
        call_kwargs: dict[str, Any] = llm._client.chat.completions.create.call_args.kwargs  # type: ignore[attr-defined]
        sent_user = next(
            m["content"] for m in call_kwargs["messages"] if m["role"] == "user"
        )
        enc = tiktoken.get_encoding("cl100k_base")
        # Truncated user should fit within (max_input_tokens - len(system_tokens))
        assert len(enc.encode(sent_user)) <= 200
        assert "[... truncated ...]" in sent_user


# ---------------------------------------------------------------------------
# Fix 3: Schema-validation retry counter and warning
# ---------------------------------------------------------------------------


def _invalid_response() -> MagicMock:
    """LLM returns JSON missing the required `count` field."""
    return _mock_response('{"field": "x"}', prompt_tokens=20, completion_tokens=10)


def _valid_response() -> MagicMock:
    return _mock_response('{"field":"x","count":3}', prompt_tokens=25, completion_tokens=12)


class TestValidationRetryCounter:
    @pytest.fixture(autouse=True)
    def _clean(self) -> None:
        _reset_retry_tracking()

    @pytest.fixture
    def director_llm(self, task_budget: TokenBudget, shift_budget: InMemoryShiftBudget) -> TokenCountedLLM:
        """A director-role LLM (uses kimi-k2.6)."""
        instance = TokenCountedLLM(role="director", token_budget=task_budget, shift_budget=shift_budget)
        fake_client = MagicMock()
        fake_client.chat.completions.create = AsyncMock()
        instance._client = fake_client  # type: ignore[assignment]
        return instance

    @pytest.mark.asyncio
    async def test_validation_retry_counter_increments(self, llm: TokenCountedLLM) -> None:
        """Each schema-validation retry increments the process-level counter."""
        for _ in range(3):
            llm._client.chat.completions.create.side_effect = [_invalid_response(), _valid_response()]  # type: ignore[attr-defined]
            await llm.complete(system="s", user="u", schema=_Schema, max_output_tokens=200)
        model_id = llm._model
        assert _validation_retry_counter.get(model_id, 0) == 3

    @pytest.mark.asyncio
    async def test_validation_warning_fires_at_threshold(
        self, llm: TokenCountedLLM, caplog: Any
    ) -> None:
        """At exactly _RETRY_WARNING_THRESHOLD retries, a WARNING is emitted once."""
        with caplog.at_level(logging.WARNING, logger="agency.llm"):
            for _ in range(_RETRY_WARNING_THRESHOLD):
                llm._client.chat.completions.create.side_effect = [_invalid_response(), _valid_response()]  # type: ignore[attr-defined]
                await llm.complete(system="s", user="u", schema=_Schema, max_output_tokens=200)

        warnings = [r for r in caplog.records if "schema_validation_retries_elevated" in r.getMessage()]
        assert len(warnings) == 1, f"Expected 1 warning, got {len(warnings)}"
        model_id = llm._model
        assert model_id in warnings[0].getMessage()
        # Counter resets after warning
        assert _validation_retry_counter.get(model_id, 0) == 0

    @pytest.mark.asyncio
    async def test_validation_warning_does_not_fire_below_threshold(
        self, llm: TokenCountedLLM, caplog: Any
    ) -> None:
        """No warning when retries < _RETRY_WARNING_THRESHOLD."""
        with caplog.at_level(logging.WARNING, logger="agency.llm"):
            for _ in range(_RETRY_WARNING_THRESHOLD - 1):
                llm._client.chat.completions.create.side_effect = [_invalid_response(), _valid_response()]  # type: ignore[attr-defined]
                await llm.complete(system="s", user="u", schema=_Schema, max_output_tokens=200)

        warnings = [r for r in caplog.records if "schema_validation_retries_elevated" in r.getMessage()]
        assert len(warnings) == 0

    @pytest.mark.asyncio
    async def test_window_reset(self, llm: TokenCountedLLM, monkeypatch: Any) -> None:
        """Advancing time past the window resets the counter for the next call."""
        fake_time = [1000.0]
        monkeypatch.setattr("agency.llm.time.monotonic", lambda: fake_time[0])

        llm._client.chat.completions.create.side_effect = [_invalid_response(), _valid_response()]  # type: ignore[attr-defined]
        await llm.complete(system="s", user="u", schema=_Schema, max_output_tokens=200)

        model_id = llm._model
        assert _validation_retry_counter.get(model_id, 0) == 1

        # Advance past the window
        fake_time[0] += _RETRY_WINDOW_SECONDS + 1

        llm._client.chat.completions.create.side_effect = [_invalid_response(), _valid_response()]  # type: ignore[attr-defined]
        await llm.complete(system="s", user="u", schema=_Schema, max_output_tokens=200)

        # Counter should be 1 again (new window), not 2
        assert _validation_retry_counter.get(model_id, 0) == 1

    @pytest.mark.asyncio
    async def test_per_model_isolation(
        self,
        llm: TokenCountedLLM,
        director_llm: TokenCountedLLM,
    ) -> None:
        """Retries on the workhorse model do not affect the director counter."""
        for _ in range(3):
            llm._client.chat.completions.create.side_effect = [_invalid_response(), _valid_response()]  # type: ignore[attr-defined]
            await llm.complete(system="s", user="u", schema=_Schema, max_output_tokens=200)

        for _ in range(2):
            director_llm._client.chat.completions.create.side_effect = [_invalid_response(), _valid_response()]  # type: ignore[attr-defined]
            await director_llm.complete(system="s", user="u", schema=_Schema, max_output_tokens=200)

        wh_model = llm._model
        dir_model = director_llm._model
        assert _validation_retry_counter.get(wh_model, 0) == 3
        assert _validation_retry_counter.get(dir_model, 0) == 2
        assert wh_model != dir_model
