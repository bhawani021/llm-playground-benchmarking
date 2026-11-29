
import pytest

from pydantic import ValidationError

from src.inference_config import InferenceConfig


def test_default_config():

    config = InferenceConfig()

    assert config.temperature == 0.7
    assert config.top_k == 40
    assert config.top_p == 0.9
    assert config.seed == 42
    assert config.num_predict == 512


def test_custom_config():

    config = InferenceConfig(
        temperature=0.2,
        top_k=20,
        top_p=0.8,
        seed=100,
        num_predict=256
    )

    assert config.model_dump() == {
        "temperature": 0.2,
        "top_k": 20,
        "top_p": 0.8,
        "seed": 100,
        "num_predict": 256
    }


@pytest.mark.parametrize(
    "temperature",
    [-0.1, 2.1]
)
def test_invalid_temperature(temperature):

    with pytest.raises(ValidationError):
        InferenceConfig(temperature=temperature)


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(top_k):

    with pytest.raises(ValidationError):
        InferenceConfig(top_k=top_k)


@pytest.mark.parametrize(
    "top_p",
    [-0.1, 0.0, 1.1]
)
def test_invalid_top_p(top_p):

    with pytest.raises(ValidationError):
        InferenceConfig(top_p=top_p)


def test_invalid_seed():

    with pytest.raises(ValidationError):
        InferenceConfig(seed=-1)


@pytest.mark.parametrize("num_predict", [0, -1])
def test_invalid_num_predict(num_predict):

    with pytest.raises(ValidationError):
        InferenceConfig(num_predict=num_predict)


@pytest.mark.parametrize("temperature", [0.0, 2.0])
def test_valid_temperature_boundary(temperature):

    config = InferenceConfig(temperature=temperature)

    assert config.temperature == temperature


def test_valid_top_p_boundary():

    config = InferenceConfig(top_p=1.0)

    assert config.top_p == 1.0
