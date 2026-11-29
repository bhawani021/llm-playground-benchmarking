import pytest

from unittest.mock import Mock, patch

from src.model_manager import ModelManager
from src.llm_client import LLMClient


def create_model_response(*models):
    return Mock(
        models=[
            Mock(model=model)
            for model in models
        ]
    )


@patch("src.model_manager.ollama.list")
def test_list_models(mock_list):
    mock_list.return_value = create_model_response(
        "llama3.2:3b",
        "qwen2.5:3b",
        "gemma2:2b"
    )

    manager = ModelManager()

    assert manager.list_models() == [
        "gemma2:2b",
        "llama3.2:3b",
        "qwen2.5:3b"
    ]


@patch("src.model_manager.ollama.list")
def test_list_models_empty(mock_list):
    mock_list.return_value = create_model_response()

    manager = ModelManager()

    assert manager.list_models() == []


@patch("src.model_manager.ollama.list")
def test_list_models_missing_name(mock_list):
    mock_list.return_value = create_model_response(
        "llama3.2:3b",
        None,
        ""
    )

    manager = ModelManager()

    assert manager.list_models() == ["llama3.2:3b"]


@patch("src.model_manager.ollama.list")
def test_model_available(mock_list):
    mock_list.return_value = create_model_response(
        "llama3.2:3b"
    )

    manager = ModelManager()

    assert manager.is_model_available("llama3.2:3b")


@patch("src.model_manager.ollama.list")
def test_model_not_available(mock_list):
    mock_list.return_value = create_model_response(
        "llama3.2:3b"
    )

    manager = ModelManager()

    assert not manager.is_model_available("gemma2:2b")


@pytest.mark.parametrize(
    "model",
    [
        "llama3.2:3b",
        "llama3.2:1b",
        "qwen2.5:3b",
        "gemma2:2b"
    ]
)
@patch("src.model_manager.ollama.list")
def test_create_client(mock_list, model):
    mock_list.return_value = create_model_response(model)

    manager = ModelManager()

    client = manager.create_client(model)

    assert isinstance(client, LLMClient)
    assert client.model == model
    assert client.context_window == 4096


@patch("src.model_manager.ollama.list")
def test_create_client_custom_context(mock_list):
    mock_list.return_value = create_model_response(
        "llama3.2:3b"
    )

    manager = ModelManager()

    client = manager.create_client(
        model="llama3.2:3b",
        context_window=8192
    )

    assert client.context_window == 8192


@patch("src.model_manager.ollama.list")
def test_create_client_unavailable_model(mock_list):
    mock_list.return_value = create_model_response(
        "llama3.2:4b"
    )

    manager = ModelManager()

    with pytest.raises(
            ValueError,
            match="Model not available"
    ):
        manager.create_client("unknown-model")


@pytest.mark.parametrize("model", ["", " ", "\n", "\t"])
@patch("src.model_manager.ollama.list")
def test_create_client_empty_model(mock_list, model):
    manager = ModelManager()

    with pytest.raises(
            ValueError,
            match="Model name cannot be empty"
    ):
        manager.create_client(model)

    mock_list.assert_not_called()


@patch("src.model_manager.ollama.list")
def test_create_client_invalid_context(mock_list):
    mock_list.return_value = create_model_response(
        "llama3.2:3b"
    )

    manager = ModelManager()

    with pytest.raises(
            ValueError,
            match="Context window must be positive"
    ):
        manager.create_client(
            model="llama3.2:3b",
            context_window=0
        )


@patch("src.model_manager.ollama.list")
def test_list_models_connection_failure(mock_list):
    mock_list.side_effect = ConnectionError(
        "Ollama unavailable"
    )

    manager = ModelManager()

    with pytest.raises(ConnectionError):
        manager.list_models()


@patch("src.llm_client.ollama.chat")
@patch("src.model_manager.ollama.list")
def test_selected_model_used_for_streaming(
        mock_list,
        mock_chat
):
    mock_list.return_value = create_model_response(
        "qwen2.5:3b"
    )

    mock_chat.return_value = iter([
        Mock(
            message=Mock(content="Hello"),
            done=True,
            prompt_eval_count=10,
            eval_count=1
        )
    ])

    manager = ModelManager()

    client = manager.create_client("qwen2.5:3b")

    chunks = list(client.chat_stream("Hello"))

    assert chunks[0] == "Hello"

    mock_chat.assert_called_once_with(
        model="qwen2.5:3b",
        messages=[
            {"role": "user", "content": "Hello"}
        ],
        options={"num_ctx": 4096},
        stream=True
    )
