
import pytest

from pydantic import ValidationError

from src.token_usage import TokenUsage
from src.inference_metrics import InferenceMetrics


def create_metrics(
    latency=5.0,
    ttft=1.0,
    completion_tokens=101
):

    return InferenceMetrics(
        request_id="request-123",
        model="llama3.2:3b",
        total_latency=latency,
        time_to_first_token=ttft,
        token_usage=TokenUsage(
            prompt_tokens=50,
            completion_tokens=completion_tokens,
            context_window=4096
        )
    )


def test_total_latency():

    metrics = create_metrics()

    assert metrics.total_latency == 5.0


def test_time_to_first_token():

    metrics = create_metrics()

    assert metrics.time_to_first_token == 1.0


def test_generation_time():

    metrics = create_metrics()

    assert metrics.generation_time == 4.0


def test_tokens_per_second():

    metrics = create_metrics()

    assert metrics.tokens_per_second == 25.0


def test_zero_generation_time():

    metrics = create_metrics(
        latency=1.0,
        ttft=1.0
    )

    assert metrics.tokens_per_second == 0.0


def test_no_first_token():

    metrics = create_metrics(ttft=None)

    assert metrics.generation_time == 0.0
    assert metrics.tokens_per_second == 0.0


def test_zero_output_tokens():

    metrics = create_metrics(completion_tokens=0)

    assert metrics.tokens_per_second == 0.0


def test_single_output_token():

    metrics = create_metrics(completion_tokens=1)

    assert metrics.tokens_per_second == 0.0


def test_token_usage():

    metrics = create_metrics()

    assert metrics.token_usage.total_tokens == 151


@pytest.mark.parametrize("latency", [-1.0, -0.1])
def test_invalid_latency(latency):

    with pytest.raises(ValidationError):
        create_metrics(latency=latency)


@pytest.mark.parametrize("ttft", [-1.0, -0.1])
def test_invalid_ttft(ttft):

    with pytest.raises(ValidationError):
        create_metrics(ttft=ttft)
