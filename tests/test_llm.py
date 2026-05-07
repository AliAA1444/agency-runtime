"""Tests for the token-counted LLM wrapper."""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import tiktoken
from pydantic import BaseModel

from agency.circuit_breakers import InMemoryShiftBudget, TokenBudget
from agency.exceptions import BudgetExceeded, SchemaValidationFailure
from agency.llm import TokenCountedLLM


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
