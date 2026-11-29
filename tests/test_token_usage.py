
import pytest

from pydantic import ValidationError

from src.token_usage import TokenUsage, LLMResponse


def test_total_tokens():

    usage = TokenUsage(
        prompt_tokens=100,
        completion_tokens=50,
        context_window=4096
    )

    assert usage.total_tokens == 150


def test_remaining_tokens():

    usage = TokenUsage(
        prompt_tokens=100,
        completion_tokens=50,
        context_window=4096
    )

    assert usage.remaining_tokens == 3946


def test_context_utilization():

    usage = TokenUsage(
        prompt_tokens=1024,
        completion_tokens=1024,
        context_window=4096
    )

    assert usage.utilization_percentage == 50.0


def test_context_window_full():

    usage = TokenUsage(
        prompt_tokens=3072,
        completion_tokens=1024,
        context_window=4096
    )

    assert usage.remaining_tokens == 0
    assert usage.utilization_percentage == 100.0


def test_context_window_exceeded():

    usage = TokenUsage(
        prompt_tokens=4000,
        completion_tokens=200,
        context_window=4096
    )

    assert usage.remaining_tokens == 0
    assert usage.utilization_percentage > 100


@pytest.mark.parametrize(
    "prompt_tokens, completion_tokens, context_window",
    [
        (-1, 100, 4096),
        (100, -1, 4096),
        (100, 50, 0),
        (100, 50, -1)
    ]
)
def test_invalid_token_usage(
    prompt_tokens,
    completion_tokens,
    context_window
):

    with pytest.raises(ValidationError):
        TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            context_window=context_window
        )


def test_llm_response():

    response = LLMResponse(
        content="Hello",
        token_usage=TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            context_window=4096
        )
    )

    assert response.content == "Hello"
    assert response.token_usage.total_tokens == 15
