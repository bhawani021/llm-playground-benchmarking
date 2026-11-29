
from unittest.mock import Mock, patch

import pytest

from src.ui_service import UIService
from src.model_manager import ModelManager
from src.inference_config import InferenceConfig
from src.inference_metrics import InferenceMetrics
from src.token_usage import TokenUsage
from src.benchmark_result import BenchmarkResult


@pytest.fixture
def manager():
    return Mock(spec=ModelManager)


@pytest.fixture
def service(manager):
    return UIService(manager=manager)


@pytest.fixture
def config():
    return InferenceConfig()


@pytest.fixture
def metrics():

    return InferenceMetrics(
        request_id="request-001",
        model="llama3.2:3b",
        total_latency=5.0,
        time_to_first_token=1.0,
        token_usage=TokenUsage(
            prompt_tokens=50,
            completion_tokens=101,
            context_window=4096
        )
    )


@pytest.fixture
def results(metrics):

    return [
        BenchmarkResult(
            model="llama3.2:3b",
            runs=[metrics]
        )
    ]


def test_default_manager():

    assert isinstance(
        UIService().manager,
        ModelManager
    )


def test_custom_manager(service, manager):

    assert service.manager is manager


def test_list_models(service, manager):

    manager.list_models.return_value = [
        "llama3.2:3b",
        "qwen2.5:3b"
    ]

    assert service.list_models() == [
        "llama3.2:3b",
        "qwen2.5:3b"
    ]

    manager.list_models.assert_called_once()


def test_empty_model_list(service, manager):

    manager.list_models.return_value = []

    assert service.list_models() == []


def test_model_discovery_failure(service, manager):

    manager.list_models.side_effect = ConnectionError(
        "Ollama unavailable"
    )

    with pytest.raises(ConnectionError):
        service.list_models()


def test_valid_request(service, config):

    service.validate_request(
        prompt="Explain AI",
        config=config,
        context_window=4096
    )


@pytest.mark.parametrize("prompt", ["", " ", "\n"])
def test_empty_prompt(service, config, prompt):

    with pytest.raises(
        ValueError,
        match="Prompt cannot be empty"
    ):

        service.validate_request(
            prompt=prompt,
            config=config,
            context_window=4096
        )


@pytest.mark.parametrize("context_window", [0, -1])
def test_invalid_context_window(
    service,
    config,
    context_window
):

    with pytest.raises(
        ValueError,
        match="Context window must be positive"
    ):

        service.validate_request(
            prompt="Explain AI",
            config=config,
            context_window=context_window
        )


@pytest.mark.parametrize("num_predict", [4096, 8192])
def test_invalid_output_token_limit(
    service,
    num_predict
):

    with pytest.raises(
        ValueError,
        match="Output token limit"
    ):

        service.validate_request(
            prompt="Explain AI",
            config=InferenceConfig(
                num_predict=num_predict
            ),
            context_window=4096
        )


@patch("src.ui_service.ObservableLLMClient")
def test_generate_response(
    observable_client,
    service,
    manager,
    config,
    metrics
):

    observable_client.return_value.chat_stream.return_value = iter([
        "Artificial ",
        "intelligence",
        metrics
    ])

    result = list(service.generate(
        model="llama3.2:3b",
        prompt="Explain AI",
        system_prompt="You are helpful",
        config=config,
        context_window=4096
    ))

    assert result == [
        "Artificial ",
        "intelligence",
        metrics
    ]

    manager.create_client.assert_called_once_with(
        model="llama3.2:3b",
        context_window=4096
    )

    observable_client.assert_called_once_with(
        manager.create_client.return_value
    )

    observable_client.return_value.chat_stream.assert_called_once_with(
        prompt="Explain AI",
        system_prompt="You are helpful",
        config=config
    )


def test_generate_invalid_prompt(
    service,
    manager,
    config
):

    with pytest.raises(ValueError):

        list(service.generate(
            model="llama3.2:3b",
            prompt="",
            system_prompt="",
            config=config,
            context_window=4096
        ))

    manager.create_client.assert_not_called()


def test_generate_model_failure(
    service,
    manager,
    config
):

    manager.create_client.side_effect = ValueError(
        "Model unavailable"
    )

    with pytest.raises(
        ValueError,
        match="Model unavailable"
    ):

        list(service.generate(
            model="unknown-model",
            prompt="Explain AI",
            system_prompt="",
            config=config,
            context_window=4096
        ))


@patch("src.ui_service.ObservableLLMClient")
def test_generate_inference_failure(
    observable_client,
    service,
    config
):

    observable_client.return_value.chat_stream.side_effect = (
        RuntimeError("Inference failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Inference failed"
    ):

        list(service.generate(
            model="llama3.2:3b",
            prompt="Explain AI",
            system_prompt="",
            config=config,
            context_window=4096
        ))


@patch("src.ui_service.BenchmarkRunner")
def test_benchmark(
    benchmark_runner,
    service,
    manager,
    config,
    results
):

    benchmark_runner.return_value.run.return_value = results

    actual = service.benchmark(
        models=["llama3.2:3b"],
        prompt="Explain AI",
        system_prompt="You are helpful",
        config=config,
        iterations=3,
        warmup_runs=1,
        context_window=4096
    )

    assert actual == results

    benchmark_runner.assert_called_once_with(
        model_manager=manager
    )

    benchmark_runner.return_value.run.assert_called_once_with(
        models=["llama3.2:3b"],
        prompt="Explain AI",
        system_prompt="You are helpful",
        config=config,
        iterations=3,
        warmup_runs=1,
        context_window=4096
    )


@pytest.mark.parametrize(
    "models,prompt,iterations,warmup_runs",
    [
        ([], "Explain AI", 3, 1),
        (["llama3.2:3b"], "", 3, 1),
        (["llama3.2:3b"], "Explain AI", 0, 1),
        (["llama3.2:3b"], "Explain AI", 3, -1)
    ]
)
@patch("src.ui_service.BenchmarkRunner")
def test_invalid_benchmark_request(
    benchmark_runner,
    service,
    config,
    models,
    prompt,
    iterations,
    warmup_runs
):

    with pytest.raises(ValueError):

        service.benchmark(
            models=models,
            prompt=prompt,
            system_prompt="",
            config=config,
            iterations=iterations,
            warmup_runs=warmup_runs,
            context_window=4096
        )

    benchmark_runner.assert_not_called()


@patch("src.ui_service.BenchmarkRunner")
def test_benchmark_failure(
    benchmark_runner,
    service,
    config
):

    benchmark_runner.return_value.run.side_effect = (
        RuntimeError("Benchmark failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Benchmark failed"
    ):

        service.benchmark(
            models=["llama3.2:3b"],
            prompt="Explain AI",
            system_prompt="",
            config=config,
            iterations=3,
            warmup_runs=1,
            context_window=4096
        )


def test_benchmark_rows(results):

    assert UIService.benchmark_rows(results) == [
        {
            "Model": "llama3.2:3b",
            "Runs": 1,
            "Avg Latency (s)": 5.0,
            "Min Latency (s)": 5.0,
            "Max Latency (s)": 5.0,
            "Avg TTFT (s)": 1.0,
            "Avg TPS": 25.0,
            "Avg Input Tokens": 50,
            "Avg Output Tokens": 101,
            "Total Tokens": 151
        }
    ]


def test_empty_benchmark_rows():

    assert UIService.benchmark_rows([]) == []


def test_inference_run_rows(results):

    assert UIService.inference_run_rows(results) == [
        {
            "Model": "llama3.2:3b",
            "Run": 1,
            "Request ID": "request-001",
            "Latency (s)": 5.0,
            "TTFT (s)": 1.0,
            "TPS": 25.0,
            "Input Tokens": 50,
            "Output Tokens": 101,
            "Total Tokens": 151
        }
    ]


def test_empty_inference_run_rows():

    assert UIService.inference_run_rows([]) == []
