
import pytest

from unittest.mock import Mock, patch

from src.llm_client import LLMClient
from src.token_usage import TokenUsage
from src.inference_config import InferenceConfig
from src.inference_metrics import InferenceMetrics
from src.observability import ObservableLLMClient


def create_usage():

    return TokenUsage(
        prompt_tokens=50,
        completion_tokens=101,
        context_window=4096
    )


def create_client(*chunks):

    client = Mock(spec=LLMClient)

    client.model = "llama3.2:3b"

    client.chat_stream.return_value = iter(chunks)

    return client


@patch("src.observability.perf_counter")
def test_streaming_metrics(mock_time):

    mock_time.side_effect = [0.0, 1.0, 5.0]

    client = create_client(
        "Hello",
        " world",
        create_usage()
    )

    observable = ObservableLLMClient(client)

    chunks = list(observable.chat_stream("Hello"))

    assert chunks[:-1] == ["Hello", " world"]

    metrics = chunks[-1]

    assert isinstance(metrics, InferenceMetrics)
    assert metrics.total_latency == 5.0
    assert metrics.time_to_first_token == 1.0
    assert metrics.tokens_per_second == 25.0


def test_request_id():

    client = create_client("Hello", create_usage())

    observable = ObservableLLMClient(client)

    metrics = list(observable.chat_stream("Hello"))[-1]

    assert metrics.request_id


def test_unique_request_ids():

    client = create_client()

    client.chat_stream.side_effect = [
        iter(["Hello", create_usage()]),
        iter(["Hello", create_usage()])
    ]

    observable = ObservableLLMClient(client)

    first = list(observable.chat_stream("Hello"))[-1]
    second = list(observable.chat_stream("Hello"))[-1]

    assert first.request_id != second.request_id


def test_model_name():

    client = create_client("Hello", create_usage())

    observable = ObservableLLMClient(client)

    metrics = list(observable.chat_stream("Hello"))[-1]

    assert metrics.model == "llama3.2:3b"


def test_inference_config_forwarded():

    client = create_client("Hello", create_usage())

    observable = ObservableLLMClient(client)

    config = InferenceConfig(temperature=0.2)

    list(observable.chat_stream(
        prompt="Hello",
        system_prompt="Be concise",
        config=config
    ))

    client.chat_stream.assert_called_once_with(
        prompt="Hello",
        system_prompt="Be concise",
        config=config
    )


@patch("src.observability.perf_counter")
def test_no_generated_text(mock_time):

    mock_time.side_effect = [0.0, 2.0]

    client = create_client(
        TokenUsage(
            prompt_tokens=10,
            completion_tokens=0,
            context_window=4096
        )
    )

    observable = ObservableLLMClient(client)

    chunks = list(observable.chat_stream("Hello"))

    assert len(chunks) == 1
    assert chunks[0].time_to_first_token is None
    assert chunks[0].tokens_per_second == 0.0


def test_missing_token_usage():

    client = create_client("Hello")

    observable = ObservableLLMClient(client)

    with pytest.raises(
        RuntimeError,
        match="Token usage unavailable"
    ):
        list(observable.chat_stream("Hello"))


def test_inference_failure():

    client = create_client()

    client.chat_stream.side_effect = ConnectionError(
        "Ollama unavailable"
    )

    observable = ObservableLLMClient(client)

    with pytest.raises(ConnectionError):
        list(observable.chat_stream("Hello"))


@patch("src.observability.logger")
def test_success_logging(mock_logger):

    client = create_client("Hello", create_usage())

    observable = ObservableLLMClient(client)

    list(observable.chat_stream("Hello"))

    assert mock_logger.info.call_count == 2

    call = mock_logger.info.call_args

    assert call.args[0] == "inference_completed"

    event = call.kwargs["extra"]["event_data"]

    assert event["status"] == "success"
    assert event["total_tokens"] == 151


@patch("src.observability.logger")
def test_failure_logging(mock_logger):

    client = create_client()

    client.chat_stream.side_effect = ConnectionError(
        "Ollama unavailable"
    )

    observable = ObservableLLMClient(client)

    with pytest.raises(ConnectionError):
        list(observable.chat_stream("Hello"))

    call = mock_logger.error.call_args

    assert call.args[0] == "inference_failed"

    event = call.kwargs["extra"]["event_data"]

    assert event["status"] == "failure"
    assert event["error_type"] == "ConnectionError"


@patch("src.observability.logger")
def test_prompt_not_logged(mock_logger):

    client = create_client("Hello", create_usage())

    observable = ObservableLLMClient(client)

    list(observable.chat_stream(
        "Sensitive customer information"
    ))

    assert (
        "Sensitive customer information"
        not in str(mock_logger.mock_calls)
    )


def test_interrupted_stream():

    def interrupted_stream():

        yield "Hello"

        raise ConnectionError("Connection interrupted")

    client = create_client()

    client.chat_stream.return_value = interrupted_stream()

    observable = ObservableLLMClient(client)

    stream = observable.chat_stream("Hello")

    assert next(stream) == "Hello"

    with pytest.raises(ConnectionError):
        next(stream)
