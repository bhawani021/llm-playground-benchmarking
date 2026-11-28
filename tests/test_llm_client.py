from unittest.mock import patch, Mock

import pytest

from src.llm_client import LLMClient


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
