import pytest

from core.inference import MODEL_SPECS, get_model_spec


def test_model_registry_is_complete():
    assert "core" in MODEL_SPECS
    assert "config-e" in MODEL_SPECS
    assert "pro" in MODEL_SPECS
    assert get_model_spec("config-e").name == "config-e"


def test_unknown_model_has_clear_error():
    with pytest.raises(ValueError, match="Unknown model"):
        get_model_spec("not-a-model")
