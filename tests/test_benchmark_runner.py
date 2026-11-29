import pytest

from unittest.mock import Mock, patch

from src.model_manager import ModelManager
from src.benchmark_runner import BenchmarkRunner
from src.inference_config import InferenceConfig
from src.inference_metrics import InferenceMetrics
from src.token_usage import TokenUsage


def create_metrics(model="llama3.2:3b", latency=5.0):

    return InferenceMetrics(
        request_id="request-1",
        model=model,
        total_latency=latency,
        time_to_first_token=1.0,
        token_usage=TokenUsage(
            prompt_tokens=50,
            completion_tokens=101,
            context_window=4096
        )
    )


@pytest.fixture
def manager():
    return Mock(spec=ModelManager)


@pytest.fixture
def runner(manager):
    return BenchmarkRunner(manager)


@pytest.fixture
def observable():

    with patch(
        "src.benchmark_runner.ObservableLLMClient"
    ) as mock_class:

        client = mock_class.return_value

        client.chat_stream.side_effect = (
            lambda **kwargs: iter([
                "AI response",
                create_metrics()
            ])
        )

        yield client


def test_single_model(runner, observable):

    results = runner.run(
        models=["llama3.2:3b"],
        prompt="What is AI?",
        iterations=3
    )

    assert len(results) == 1
    assert results[0].model == "llama3.2:3b"
    assert results[0].total_runs == 3


def test_multiple_models(runner, manager, observable):

    manager.create_client.side_effect = (
        lambda model, context_window: Mock(model=model)
    )

    def create_observable(client):
        wrapper = Mock()

        wrapper.chat_stream.side_effect = (
            lambda **kwargs: iter([
                create_metrics(model=client.model)
            ])
        )

        return wrapper

    with patch(
        "src.benchmark_runner.ObservableLLMClient",
        side_effect=create_observable
    ):
        results = runner.run(
            models=["llama3.2:3b", "qwen2.5:3b"],
            prompt="What is AI?",
            iterations=2
        )

    assert len(results) == 2
    assert results[0].model == "llama3.2:3b"
    assert results[1].model == "qwen2.5:3b"

    assert all(
        result.total_runs == 2 for result in results
    )

    assert manager.create_client.call_count == 2


def test_iteration_count(runner, observable):

    runner.run(
        models=["llama3.2:3b"],
        prompt="What is AI?",
        iterations=5,
        warmup_runs=0
    )

    assert observable.chat_stream.call_count == 5


def test_warmup_excluded_from_results(runner, observable):

    observable.chat_stream.side_effect = [
        iter([create_metrics(latency=100.0)]),
        iter([create_metrics(latency=5.0)]),
        iter([create_metrics(latency=7.0)])
    ]

    results = runner.run(
        models=["llama3.2:3b"],
        prompt="What is AI?",
        iterations=2,
        warmup_runs=1
    )

    assert observable.chat_stream.call_count == 3
    assert results[0].total_runs == 2
    assert results[0].average_latency == 6.0


def test_configuration_forwarded(runner, observable):

    config = InferenceConfig(
        temperature=0.0,
        seed=42,
        num_predict=128
    )

    runner.run(
        models=["llama3.2:3b"],
        prompt="What is AI?",
        system_prompt="Answer briefly.",
        config=config,
        iterations=1,
        warmup_runs=0
    )

    observable.chat_stream.assert_called_once_with(
        prompt="What is AI?",
        system_prompt="Answer briefly.",
        config=config
    )


def test_context_window(runner, manager, observable):

    runner.run(
        models=["llama3.2:3b"],
        prompt="What is AI?",
        context_window=8192
    )

    manager.create_client.assert_called_once_with(
        model="llama3.2:3b",
        context_window=8192
    )


def test_empty_models(runner):

    with pytest.raises(
        ValueError,
        match="At least one model is required"
    ):
        runner.run(models=[], prompt="What is AI?")


@pytest.mark.parametrize("prompt", ["", " ", "\n", "\t"])
def test_empty_prompt(runner, prompt):

    with pytest.raises(
        ValueError,
        match="Prompt cannot be empty"
    ):
        runner.run(
            models=["llama3.2:3b"],
            prompt=prompt
        )


@pytest.mark.parametrize("iterations", [0, -1])
def test_invalid_iterations(runner, iterations):

    with pytest.raises(
        ValueError,
        match="Iterations must be positive"
    ):
        runner.run(
            models=["llama3.2:3b"],
            prompt="What is AI?",
            iterations=iterations
        )


def test_invalid_warmup_runs(runner):

    with pytest.raises(
        ValueError,
        match="Warmup runs cannot be negative"
    ):
        runner.run(
            models=["llama3.2:3b"],
            prompt="What is AI?",
            warmup_runs=-1
        )


@pytest.mark.parametrize("context_window", [0, -1])
def test_invalid_context_window(runner, context_window):

    with pytest.raises(
        ValueError,
        match="Context window must be positive"
    ):
        runner.run(
            models=["llama3.2:3b"],
            prompt="What is AI?",
            context_window=context_window
        )


def test_missing_metrics(runner, observable):

    observable.chat_stream.side_effect = (
        lambda **kwargs: iter(["AI response"])
    )

    with pytest.raises(
        RuntimeError,
        match="Inference metrics unavailable"
    ):
        runner.run(
            models=["llama3.2:3b"],
            prompt="What is AI?",
            warmup_runs=0
        )


def test_inference_failure(runner, observable):

    observable.chat_stream.side_effect = ConnectionError(
        "Ollama unavailable"
    )

    with pytest.raises(ConnectionError):
        runner.run(
            models=["llama3.2:3b"],
            prompt="What is AI?",
            warmup_runs=0
        )


def test_unavailable_model(runner, manager):

    manager.create_client.side_effect = ValueError(
        "Model not available"
    )

    with pytest.raises(
        ValueError,
        match="Model not available"
    ):
        runner.run(
            models=["unknown-model"],
            prompt="What is AI?"
        )