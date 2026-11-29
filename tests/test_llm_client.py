from unittest.mock import patch, Mock

import pytest

from src.llm_client import LLMClient
from src.inference_config import InferenceConfig


def test_default_model():
    client = LLMClient()

    assert client.model == "llama3.2:3b"


def test_custom_model():
    client = LLMClient(model="qwen2.5:3b")

    assert client.model == "qwen2.5:3b"


@patch("src.llm_client.ollama.generate")
def test_generate_response(mock_generate):
    mock_generate.return_value = Mock(
        response="Artificial intelligence is a field of computer science."
    )

    client = LLMClient()

    response = client.generate("What is AI?")

    assert response == (
        "Artificial intelligence is a field of computer science."
    )

    mock_generate.assert_called_once_with(
        model="llama3.2:3b",
        prompt="What is AI?"
    )


@pytest.mark.parametrize("prompt", ["", " ", "\n", "\t"])
@patch("src.llm_client.ollama.generate")
def test_empty_prompt(mock_generate, prompt):
    client = LLMClient()

    with pytest.raises(
            ValueError,
            match="Prompt cannot be empty"
    ):
        client.generate(prompt)

    mock_generate.assert_not_called()


@patch("src.llm_client.ollama.generate")
def test_ollama_connection_failure(mock_generate):
    mock_generate.side_effect = ConnectionError(
        "Ollama server unavailable"
    )

    client = LLMClient()

    with pytest.raises(
            ConnectionError,
            match="Ollama server unavailable"
    ):
        client.generate("What is AI?")


@patch("src.llm_client.ollama.chat")
def test_chat_without_system_prompt(mock_chat):
    mock_chat.return_value = Mock(
        message=Mock(content="Hello")
    )

    client = LLMClient()

    response = client.chat("Hello")

    assert response == "Hello"

    mock_chat.assert_called_once_with(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": "Hello"
            }
        ]
    )


@patch("src.llm_client.ollama.chat")
def test_chat_with_system_prompt(mock_chat):
    mock_chat.return_value = Mock(
        message=Mock(content="Positive")
    )

    client = LLMClient()

    response = client.chat(
        prompt="Excellent service",
        system_prompt="Classify feedback"
    )

    assert response == "Positive"

    mock_chat.assert_called_once_with(
        model="llama3.2:3b",
        messages=[
            {
                "role": "system",
                "content": "Classify feedback"
            },
            {
                "role": "user",
                "content": "Excellent service"
            }
        ]
    )


@patch("src.llm_client.ollama.chat")
def test_one_shot_prompting(mock_chat):
    mock_chat.return_value = Mock(
        message=Mock(content="Negative")
    )

    client = LLMClient()

    response = client.chat(
        prompt="Bad experience",
        system_prompt="Classify feedback",
        examples=[
            ("Excellent service", "Positive")
        ]
    )

    assert response == "Negative"

    messages = mock_chat.call_args.kwargs["messages"]

    assert len(messages) == 4

    assert messages[1] == {
        "role": "user",
        "content": "Excellent service"
    }

    assert messages[2] == {
        "role": "assistant",
        "content": "Positive"
    }

    assert messages[3] == {
        "role": "user",
        "content": "Bad experience"
    }


@patch("src.llm_client.ollama.chat")
def test_few_shot_prompting(mock_chat):
    mock_chat.return_value = Mock(
        message=Mock(content="Neutral")
    )

    client = LLMClient()

    response = client.chat(
        prompt="Order arrived today",
        system_prompt="Classify feedback",
        examples=[
            ("Excellent service", "Positive"),
            ("Damaged product", "Negative")
        ]
    )

    assert response == "Neutral"

    messages = mock_chat.call_args.kwargs["messages"]

    assert messages == [
        {
            "role": "system",
            "content": "Classify feedback"
        },
        {
            "role": "user",
            "content": "Excellent service"
        },
        {
            "role": "assistant",
            "content": "Positive"
        },
        {
            "role": "user",
            "content": "Damaged product"
        },
        {
            "role": "assistant",
            "content": "Negative"
        },
        {
            "role": "user",
            "content": "Order arrived today"
        }
    ]


@pytest.mark.parametrize("prompt", ["", " ", "\n", "\t"])
@patch("src.llm_client.ollama.chat")
def test_chat_empty_prompt(mock_chat, prompt):
    client = LLMClient()

    with pytest.raises(
            ValueError,
            match="Prompt cannot be empty"
    ):
        client.chat(prompt)

    mock_chat.assert_not_called()


@patch("src.llm_client.ollama.chat")
def test_chat_connection_failure(mock_chat):
    mock_chat.side_effect = ConnectionError(
        "Ollama server unavailable"
    )

    client = LLMClient()

    with pytest.raises(
            ConnectionError,
            match="Ollama server unavailable"
    ):
        client.chat("Hello")


@patch("src.llm_client.ollama.generate")
def test_generate_with_inference_config(mock_generate):
    mock_generate.return_value = Mock(
        response="Generated response"
    )

    config = InferenceConfig(
        temperature=0.2,
        top_k=20,
        top_p=0.8,
        seed=42,
        num_predict=256
    )

    client = LLMClient()

    response = client.generate(
        prompt="Explain AI",
        config=config
    )

    assert response == "Generated response"

    mock_generate.assert_called_once_with(
        model="llama3.2:3b",
        prompt="Explain AI",
        options=config.model_dump()
    )


@patch("src.llm_client.ollama.chat")
def test_chat_with_inference_config(mock_chat):
    mock_chat.return_value = Mock(
        message=Mock(content="Generated response")
    )

    config = InferenceConfig(
        temperature=0.5,
        top_k=30,
        top_p=0.85,
        seed=42,
        num_predict=128
    )

    client = LLMClient()

    response = client.chat(
        prompt="Explain AI",
        system_prompt="Be concise",
        config=config
    )

    assert response == "Generated response"

    mock_chat.assert_called_once_with(
        model="llama3.2:3b",
        messages=[
            {
                "role": "system",
                "content": "Be concise"
            },
            {
                "role": "user",
                "content": "Explain AI"
            }
        ],
        options=config.model_dump()
    )


@patch("src.llm_client.ollama.chat")
def test_chat_with_default_inference_config(mock_chat):
    mock_chat.return_value = Mock(
        message=Mock(content="Hello")
    )

    client = LLMClient()

    response = client.chat(
        prompt="Hello",
        config=InferenceConfig()
    )

    assert response == "Hello"

    options = mock_chat.call_args.kwargs["options"]

    assert options == {
        "temperature": 0.7,
        "top_k": 40,
        "top_p": 0.9,
        "seed": 42,
        "num_predict": 512
    }


def test_default_context_window():
    client = LLMClient()

    assert client.context_window == 4096


def test_custom_context_window():
    client = LLMClient(context_window=8192)

    assert client.context_window == 8192


@pytest.mark.parametrize("context_window", [0, -1])
def test_invalid_context_window(context_window):
    with pytest.raises(
            ValueError,
            match="Context window must be positive"
    ):
        LLMClient(context_window=context_window)


@patch("src.llm_client.ollama.chat")
def test_chat_with_token_usage(mock_chat):
    mock_chat.return_value = Mock(
        message=Mock(content="Hello"),
        prompt_eval_count=100,
        eval_count=50
    )

    client = LLMClient(context_window=4096)

    response = client.chat_with_usage("Hello")

    assert response.content == "Hello"
    assert response.token_usage.prompt_tokens == 100
    assert response.token_usage.completion_tokens == 50
    assert response.token_usage.total_tokens == 150
    assert response.token_usage.remaining_tokens == 3946

    mock_chat.assert_called_once_with(
        model="llama3.2:3b",
        messages=[
            {"role": "user", "content": "Hello"}
        ],
        options={"num_ctx": 4096}
    )


@patch("src.llm_client.ollama.chat")
def test_chat_with_usage_and_config(mock_chat):
    mock_chat.return_value = Mock(
        message=Mock(content="Hello"),
        prompt_eval_count=20,
        eval_count=10
    )

    client = LLMClient(context_window=8192)

    config = InferenceConfig(
        temperature=0.2,
        num_predict=100
    )

    response = client.chat_with_usage(
        prompt="Hello",
        system_prompt="Be concise",
        config=config
    )

    assert response.token_usage.total_tokens == 30

    mock_chat.assert_called_once_with(
        model="llama3.2:3b",
        messages=[
            {"role": "system", "content": "Be concise"},
            {"role": "user", "content": "Hello"}
        ],
        options={
            **config.model_dump(),
            "num_ctx": 8192
        }
    )


@patch("src.llm_client.ollama.chat")
def test_chat_with_missing_token_counts(mock_chat):
    mock_chat.return_value = Mock(
        message=Mock(content="Hello"),
        prompt_eval_count=None,
        eval_count=None
    )

    client = LLMClient()

    response = client.chat_with_usage("Hello")

    assert response.token_usage.total_tokens == 0


@patch("src.llm_client.ollama.chat")
def test_chat_with_usage_empty_prompt(mock_chat):
    client = LLMClient()

    with pytest.raises(
            ValueError,
            match="Prompt cannot be empty"
    ):
        client.chat_with_usage("")

    mock_chat.assert_not_called()


@patch("src.llm_client.ollama.chat")
def test_chat_with_usage_connection_failure(mock_chat):
    mock_chat.side_effect = ConnectionError(
        "Ollama unavailable"
    )

    client = LLMClient()

    with pytest.raises(ConnectionError):
        client.chat_with_usage("Hello")
