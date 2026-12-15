import torch
from tokenizers import Tokenizer

from core.train_config_f1 import encode_prompted_samples, extract_functions


def test_config_f1_masks_prompt_and_weights_full_signatures(tmp_path):
    source = (
        "def add(a, b):\n"
        "    result = a + b\n"
        "    return result\n"
    )
    path = tmp_path / "sample.py"
    path.write_text(source, encoding="utf-8")

    tokenizer = Tokenizer.from_file(
        "tokenizer/pythonmind_targeted_bpe.json"
    )
    functions = extract_functions(path)
    dataset, stats = encode_prompted_samples(
        functions, tokenizer, "test", emphasize_full_signature=True
    )

    assert stats["prompt_example_counts"] == {
        "name_only": 1,
        "full_signature": 3,
    }
    assert len(dataset) == 4

    _, targets = dataset.tensors
    prompts = [
        functions[0]["name_prompt"],
        functions[0]["signature_prompt"],
        functions[0]["signature_prompt"],
        functions[0]["signature_prompt"],
    ]
    for row, prompt in enumerate(prompts):
        prompt_length = len(tokenizer.encode(prompt).ids)
        first_unmasked = torch.nonzero(targets[row] != -100)[0].item()
        assert first_unmasked == prompt_length - 1
        assert torch.all(targets[row, :first_unmasked] == -100)


def test_config_f1_rejects_train_validation_name_or_ast_leakage():
    from core.train_config_f1 import audit_splits

    function = {
        "name": "same_name",
        "ast": "FunctionDef(name='same_name')",
    }
    try:
        audit_splits([function], [function])
    except ValueError as error:
        assert "Train/validation leakage" in str(error)
    else:
        raise AssertionError("Expected split leakage to be rejected")
