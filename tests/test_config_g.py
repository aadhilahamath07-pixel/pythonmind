from types import SimpleNamespace

import pytest

from core.train_config_g import (
    audit_splits,
    encode_prompted_samples,
    extract_functions,
)


class CharacterTokenizer:
    def __init__(self):
        self.ids = {"[EOS]": 256, "[PAD]": 257}

    def token_to_id(self, token):
        return self.ids.get(token)

    def encode(self, text):
        return SimpleNamespace(ids=[ord(char) for char in text])


def test_extract_functions_builds_name_and_signature_prompts(tmp_path):
    path = tmp_path / "functions.py"
    path.write_text(
        "def add(a, b):\n    return a + b\n\n"
        "def is_even(value):\n    return value % 2 == 0\n",
        encoding="utf-8",
    )
    functions = extract_functions(path)
    assert len(functions) == 2
    assert functions[0]["name_prompt"] == "def add("
    assert functions[0]["signature_prompt"] == "def add(a, b):\n"


def test_config_g_masks_prompt_tokens_and_trains_completion_tokens():
    tokenizer = CharacterTokenizer()
    functions = [{
        "name": "add",
        "source": "def add(a):\n    return a + 1",
        "name_prompt": "def add(",
        "signature_prompt": "def add(a):\n",
        "ast": "add-ast",
    }]
    dataset, stats = encode_prompted_samples(functions, tokenizer, "test")
    inputs, targets = dataset.tensors
    assert stats["total_examples"] == 2

    name_prompt_len = len(tokenizer.encode("def add(").ids)
    # The target predicting the first token after the prompt is supervised.
    assert targets[0, name_prompt_len - 1].item() != -100
    # Earlier prompt-token targets are ignored.
    assert all(targets[0, i].item() == -100 for i in range(name_prompt_len - 1))


def test_config_g_rejects_train_validation_leakage():
    item = {"name": "same", "ast": "same-ast"}
    with pytest.raises(ValueError, match="leakage"):
        audit_splits([item], [item])
