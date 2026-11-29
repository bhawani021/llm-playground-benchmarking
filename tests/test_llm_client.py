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
