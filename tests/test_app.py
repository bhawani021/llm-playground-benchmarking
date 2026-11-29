
from pathlib import Path
from unittest.mock import patch

import pytest

from streamlit.testing.v1 import AppTest

from src.inference_config import InferenceConfig
from src.inference_metrics import InferenceMetrics
from src.token_usage import TokenUsage
from src.benchmark_result import BenchmarkResult


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

MODELS = [
    "llama3.2:1b",
    "llama3.2:3b"
]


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
def benchmark_results(metrics):

    return [
        BenchmarkResult(
            model="llama3.2:3b",
            runs=[metrics]
        )
    ]


@pytest.fixture
def app():

    with patch(
        "src.ui_service.UIService.list_models",
        return_value=MODELS
    ):

        yield AppTest.from_file(
            str(APP_PATH),
            default_timeout=30
        ).run()


@pytest.fixture
def benchmark_app(app):

    app.radio(
        key="navigation"
    ).set_value("Benchmarking").run()

    return app


def generate_response(app, metrics):

    with patch(
        "src.ui_service.UIService.generate",
        return_value=iter([
            "Artificial ",
            "intelligence",
            metrics
        ])
    ):

        app.text_area(
            key="playground_prompt"
        ).set_value("Explain AI")

        app.button(
            key="generate_response"
        ).click().run()


def run_benchmark(app, results):

    with patch(
        "src.ui_service.UIService.benchmark",
        return_value=results
    ):

        app.button(
            key="run_benchmark"
        ).click().run()


def test_application_loads(app):

    assert not app.exception


def test_application_title(app):

    assert app.title[0].value == (
        "LLM Playground and Model Benchmarking"
    )


def test_navigation_options(app):

    assert app.radio(key="navigation").options == [
        "Playground",
        "Benchmarking"
    ]


def test_default_navigation(app):

    assert app.radio(
        key="navigation"
    ).value == "Playground"


def test_navigation_persistence(benchmark_app):

    benchmark_app.run()

    assert benchmark_app.radio(
        key="navigation"
    ).value == "Benchmarking"


def test_model_selection(app):

    assert app.selectbox(
        key="playground_model"
    ).options == MODELS


@pytest.mark.parametrize(
    "key,expected",
    [
        ("temperature", 0.7),
        ("top_k", 40),
        ("top_p", 0.9),
        ("num_predict", 512)
    ]
)
def test_default_inference_parameters(
    app,
    key,
    expected
):

    assert app.slider(key=key).value == expected


def test_default_seed(app):

    assert app.number_input(key="seed").value == 42


def test_default_context_window(app):

    assert app.selectbox(
        key="context_window"
    ).value == 4096


def test_context_window_change(app):

    app.selectbox(
        key="context_window"
    ).set_value(1024).run()

    assert not app.exception

    assert app.slider(
        key="num_predict"
    ).max == 1023


def test_output_tokens_clamped(app):

    app.slider(
        key="num_predict"
    ).set_value(2048).run()

    app.selectbox(
        key="context_window"
    ).set_value(1024).run()

    assert not app.exception

    assert app.slider(
        key="num_predict"
    ).value <= 1023


def test_empty_prompt(app):

    app.button(
        key="generate_response"
    ).click().run()

    assert any(
        "Please enter a prompt" in warning.value
        for warning in app.warning
    )


def test_generate_response(app, metrics):

    generate_response(app, metrics)

    assert not app.exception

    assert len(app.success) == 1

    assert app.session_state[
        "playground_result"
    ]["response"] == "Artificial intelligence"

    assert len(app.metric) == 8


def test_generate_custom_configuration(app, metrics):

    app.slider(
        key="temperature"
    ).set_value(0.2)

    app.slider(
        key="top_k"
    ).set_value(20)

    app.slider(
        key="num_predict"
    ).set_value(128)

    app.selectbox(
        key="playground_model"
    ).set_value("llama3.2:3b")

    app.text_area(
        key="playground_prompt"
    ).set_value("Explain AI")

    with patch(
        "src.ui_service.UIService.generate",
        return_value=iter([
            "AI response",
            metrics
        ])
    ) as generate:

        app.button(
            key="generate_response"
        ).click().run()

    generate.assert_called_once_with(
        model="llama3.2:3b",
        prompt="Explain AI",
        system_prompt="You are a helpful assistant.",
        config=InferenceConfig(
            temperature=0.2,
            top_k=20,
            top_p=0.9,
            seed=42,
            num_predict=128
        ),
        context_window=4096
    )


def test_response_persistence(app, metrics):

    generate_response(app, metrics)

    app.run()

    assert not app.exception

    assert app.session_state[
        "playground_result"
    ]["response"] == "Artificial intelligence"


def test_response_persistence_across_pages(app, metrics):

    generate_response(app, metrics)

    app.radio(
        key="navigation"
    ).set_value("Benchmarking").run()

    app.radio(
        key="navigation"
    ).set_value("Playground").run()

    assert not app.exception

    assert app.session_state[
        "playground_result"
    ]["response"] == "Artificial intelligence"


def test_clear_response(app, metrics):

    generate_response(app, metrics)

    app.button(
        key="clear_playground"
    ).click().run()

    assert "playground_result" not in app.session_state


def test_missing_metrics(app):

    with patch(
        "src.ui_service.UIService.generate",
        return_value=iter(["Incomplete response"])
    ):

        app.text_area(
            key="playground_prompt"
        ).set_value("Explain AI")

        app.button(
            key="generate_response"
        ).click().run()

    assert any(
        "Inference metrics not received" in error.value
        for error in app.error
    )

    assert "playground_result" not in app.session_state


def test_inference_failure(app):

    with patch(
        "src.ui_service.UIService.generate",
        side_effect=RuntimeError("Ollama failure")
    ):

        app.text_area(
            key="playground_prompt"
        ).set_value("Explain AI")

        app.button(
            key="generate_response"
        ).click().run()

    assert any(
        "Inference failed" in error.value
        for error in app.error
    )


def test_benchmark_navigation(benchmark_app):

    assert not benchmark_app.exception

    assert benchmark_app.multiselect(
        key="benchmark_models"
    ).value == MODELS


def test_benchmark_default_iterations(benchmark_app):

    assert benchmark_app.number_input(
        key="benchmark_iterations"
    ).value == 3


def test_benchmark_default_warmup(benchmark_app):

    assert benchmark_app.number_input(
        key="benchmark_warmup"
    ).value == 1


def test_benchmark_request_count(benchmark_app):

    values = {
        metric.label: metric.value
        for metric in benchmark_app.metric
    }

    assert values["Measured Requests"] == "6"
    assert values["Warmup Requests"] == "2"
    assert values["Total Requests"] == "8"


def test_benchmark_execution(
    benchmark_app,
    benchmark_results
):

    run_benchmark(
        benchmark_app,
        benchmark_results
    )

    assert not benchmark_app.exception

    assert len(benchmark_app.success) == 1

    assert len(benchmark_app.dataframe) == 2

    assert benchmark_app.session_state[
        "benchmark_results"
    ]["results"] == benchmark_results


def test_benchmark_persistence(
    benchmark_app,
    benchmark_results
):

    run_benchmark(
        benchmark_app,
        benchmark_results
    )

    benchmark_app.run()

    assert not benchmark_app.exception

    assert benchmark_app.session_state[
        "benchmark_results"
    ]["results"] == benchmark_results


def test_clear_benchmark_results(
    benchmark_app,
    benchmark_results
):

    run_benchmark(
        benchmark_app,
        benchmark_results
    )

    benchmark_app.button(
        key="clear_benchmark"
    ).click().run()

    assert (
        "benchmark_results"
        not in benchmark_app.session_state
    )


def test_benchmark_without_models(benchmark_app):

    benchmark_app.multiselect(
        key="benchmark_models"
    ).set_value([])

    benchmark_app.button(
        key="run_benchmark"
    ).click().run()

    assert any(
        "Select at least one model" in warning.value
        for warning in benchmark_app.warning
    )


def test_benchmark_empty_prompt(benchmark_app):

    benchmark_app.text_area(
        key="benchmark_prompt"
    ).set_value("")

    benchmark_app.button(
        key="run_benchmark"
    ).click().run()

    assert any(
        "Please enter a benchmark prompt" in warning.value
        for warning in benchmark_app.warning
    )


def test_benchmark_empty_results(benchmark_app):

    run_benchmark(benchmark_app, [])

    assert any(
        "No benchmark results received" in warning.value
        for warning in benchmark_app.warning
    )


def test_benchmark_failure(benchmark_app):

    with patch(
        "src.ui_service.UIService.benchmark",
        side_effect=RuntimeError("Benchmark failed")
    ):

        benchmark_app.button(
            key="run_benchmark"
        ).click().run()

    assert any(
        "Benchmark failed" in error.value
        for error in benchmark_app.error
    )


def test_no_available_models():

    with patch(
        "src.ui_service.UIService.list_models",
        return_value=[]
    ):

        app = AppTest.from_file(
            str(APP_PATH)
        ).run()

    assert not app.exception

    assert any(
        "No Ollama models available" in warning.value
        for warning in app.warning
    )


def test_ollama_unavailable():

    with patch(
        "src.ui_service.UIService.list_models",
        side_effect=ConnectionError("Ollama unavailable")
    ):

        app = AppTest.from_file(
            str(APP_PATH)
        ).run()

    assert not app.exception

    assert any(
        "Unable to connect to Ollama" in error.value
        for error in app.error
    )
