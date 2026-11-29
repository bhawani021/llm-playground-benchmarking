import pytest

from unittest.mock import Mock, patch

from src.llm_client import LLMClient
from src.inference_config import InferenceConfig
from src.token_usage import TokenUsage


def create_chunk(
        content="",
        done=False,
        prompt_tokens=None,
        completion_tokens=None
):
    return Mock(
        message=Mock(content=content),
        done=done,
        prompt_eval_count=prompt_tokens,
        eval_count=completion_tokens
    )


@patch("src.llm_client.ollama.chat")
def test_streaming_response(mock_chat):
    mock_chat.return_value = iter([
        create_chunk("Artificial"),
        create_chunk(" intelligence"),
        create_chunk(" is useful."),
        create_chunk(
            done=True,
            prompt_tokens=10,
            completion_tokens=5
        )
    ])

    client = LLMClient()

    chunks = list(client.chat_stream("What is AI?"))

    assert chunks[:-1] == [
        "Artificial",
        " intelligence",
        " is useful."
    ]

    assert isinstance(chunks[-1], TokenUsage)


@patch("src.llm_client.ollama.chat")
def test_streaming_token_usage(mock_chat):
    mock_chat.return_value = iter([
        create_chunk("Hello"),
        create_chunk(
            done=True,
            prompt_tokens=100,
            completion_tokens=50
        )
    ])

    client = LLMClient(context_window=4096)

    chunks = list(client.chat_stream("Hello"))

    usage = chunks[-1]

    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 50
    assert usage.total_tokens == 150
    assert usage.remaining_tokens == 3946


@patch("src.llm_client.ollama.chat")
def test_streaming_api_parameters(mock_chat):
    mock_chat.return_value = iter([
        create_chunk("Hello", done=True)
    ])

    client = LLMClient(context_window=8192)

    config = InferenceConfig(
        temperature=0.2,
        num_predict=100
    )

    list(client.chat_stream(
        prompt="Hello",
        system_prompt="Be concise",
        config=config
    ))

    mock_chat.assert_called_once_with(
        model="llama3.2:3b",
        messages=[
            {"role": "system", "content": "Be concise"},
            {"role": "user", "content": "Hello"}
        ],
        options={
            **config.model_dump(),
            "num_ctx": 8192
        },
        stream=True
    )


@patch("src.llm_client.ollama.chat")
def test_streaming_without_config(mock_chat):
    mock_chat.return_value = iter([
        create_chunk("Hello", done=True)
    ])

    client = LLMClient()

    list(client.chat_stream("Hello"))

    mock_chat.assert_called_once_with(
        model="llama3.2:3b",
        messages=[
            {"role": "user", "content": "Hello"}
        ],
        options={"num_ctx": 4096},
        stream=True
    )


@patch("src.llm_client.ollama.chat")
def test_streaming_empty_chunks(mock_chat):
    mock_chat.return_value = iter([
        create_chunk(""),
        create_chunk("Hello"),
        create_chunk(""),
        create_chunk(" world"),
        create_chunk(done=True)
    ])

    client = LLMClient()

    chunks = list(client.chat_stream("Hello"))

    assert chunks[:-1] == ["Hello", " world"]


@patch("src.llm_client.ollama.chat")
def test_streaming_final_chunk_with_content(mock_chat):
    mock_chat.return_value = iter([
        create_chunk("Hello"),
        create_chunk(
            content=" world",
            done=True,
            prompt_tokens=10,
            completion_tokens=2
        )
    ])

    client = LLMClient()

    chunks = list(client.chat_stream("Hello"))

    assert chunks[:-1] == ["Hello", " world"]
    assert chunks[-1].total_tokens == 12


@patch("src.llm_client.ollama.chat")
def test_streaming_missing_token_counts(mock_chat):
    mock_chat.return_value = iter([
        create_chunk("Hello"),
        create_chunk(done=True)
    ])

    client = LLMClient()

    chunks = list(client.chat_stream("Hello"))

    assert chunks[-1].total_tokens == 0


@pytest.mark.parametrize("prompt", ["", " ", "\n", "\t"])
@patch("src.llm_client.ollama.chat")
def test_streaming_invalid_prompt(mock_chat, prompt):
    client = LLMClient()

    with pytest.raises(
            ValueError,
            match="Prompt cannot be empty"
    ):
        list(client.chat_stream(prompt))

    mock_chat.assert_not_called()


@patch("src.llm_client.ollama.chat")
def test_streaming_connection_failure(mock_chat):
    mock_chat.side_effect = ConnectionError(
        "Ollama unavailable"
    )

    client = LLMClient()

    with pytest.raises(ConnectionError):
        list(client.chat_stream("Hello"))


@patch("src.llm_client.ollama.chat")
def test_streaming_interrupted_connection(mock_chat):
    def interrupted_stream():
        yield create_chunk("Hello")
        raise ConnectionError("Connection interrupted")

    mock_chat.return_value = interrupted_stream()

    client = LLMClient()

    stream = client.chat_stream("Hello")

    assert next(stream) == "Hello"

    with pytest.raises(ConnectionError):
        next(stream)


@patch("src.llm_client.ollama.chat")
def test_streaming_incomplete_response(mock_chat):
    mock_chat.return_value = iter([
        create_chunk("Incomplete response")
    ])

    client = LLMClient()

    with pytest.raises(
            RuntimeError,
            match="Stream ended before completion"
    ):
        list(client.chat_stream("Hello"))
