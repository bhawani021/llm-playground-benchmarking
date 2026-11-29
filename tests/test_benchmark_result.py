import pytest

from pydantic import ValidationError

from src.token_usage import TokenUsage
from src.inference_metrics import InferenceMetrics
from src.benchmark_result import BenchmarkResult


def create_metrics(
    latency=5.0,
    ttft=1.0,
    prompt_tokens=50,
    completion_tokens=101
):
    return InferenceMetrics(
        request_id="request-1",
        model="llama3.2:3b",
        total_latency=latency,
        time_to_first_token=ttft,
        token_usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            context_window=4096
        )
    )


@pytest.fixture
def result():
    return BenchmarkResult(
        model="llama3.2:3b",
        runs=[
            create_metrics(latency=5.0, ttft=1.0),
            create_metrics(latency=7.0, ttft=3.0)
        ]
    )


def test_total_runs(result):
    assert result.total_runs == 2


def test_average_latency(result):
    assert result.average_latency == 6.0


def test_minimum_latency(result):
    assert result.minimum_latency == 5.0


def test_maximum_latency(result):
    assert result.maximum_latency == 7.0


def test_average_ttft(result):
    assert result.average_ttft == 2.0


def test_average_tps(result):
    assert result.average_tps == 25.0


def test_average_input_tokens(result):
    assert result.average_input_tokens == 50.0


def test_average_output_tokens(result):
    assert result.average_output_tokens == 101.0


def test_total_tokens(result):
    assert result.total_tokens == 302


def test_average_ttft_with_missing_value():

    result = BenchmarkResult(
        model="llama3.2:3b",
        runs=[
            create_metrics(ttft=None),
            create_metrics(ttft=2.0)
        ]
    )

    assert result.average_ttft == 2.0


def test_average_ttft_all_missing():

    result = BenchmarkResult(
        model="llama3.2:3b",
        runs=[
            create_metrics(ttft=None),
            create_metrics(ttft=None)
        ]
    )

    assert result.average_ttft is None


def test_empty_runs():

    with pytest.raises(ValidationError):
        BenchmarkResult(
            model="llama3.2:3b",
            runs=[]
        )