from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

import core.inference as inference
from core.model import PythonMindModel
from core.inference import ModelSpec, PythonMindInference


def create_test_artifacts(root: Path, vocab_size: int = 8):
    checkpoint_dir = root / "checkpoints"
    tokenizer_dir = root / "tokenizer"
    checkpoint_dir.mkdir(parents=True)
    tokenizer_dir.mkdir(parents=True)

    vocab = {"[UNK]": 0}
    vocab.update({f"token_{index}": index for index in range(1, vocab_size)})
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tokenizer_dir / "test.json"))

    model = PythonMindModel(
        vocab_size=vocab_size,
        embedding_dim=8,
        num_heads=2,
        num_layers=1,
        max_seq_length=8,
        dropout=0.0,
    )
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "embedding_dim": 8,
        "num_heads": 2,
        "num_layers": 1,
        "max_seq_length": 8,
        "epoch": 3,
    }
    torch.save(checkpoint, checkpoint_dir / "test.pt")


def make_spec():
    return ModelSpec(
        name="test",
        backend="core",
        checkpoint="checkpoints/test.pt",
        tokenizer="tokenizer/test.json",
        description="Temporary test checkpoint",
    )


def test_inference_loads_checkpoint_and_enters_eval_mode(tmp_path, monkeypatch):
    create_test_artifacts(tmp_path)
    monkeypatch.setattr(inference, "PROJECT_ROOT", tmp_path)

    engine = PythonMindInference(make_spec())

    assert engine.model.training is False
    assert engine.checkpoint_metadata["epoch"] == 3
    assert engine.tokenizer.get_vocab_size() == 8


def test_inference_rejects_checkpoint_tokenizer_vocab_mismatch(
    tmp_path, monkeypatch
):
    create_test_artifacts(tmp_path, vocab_size=8)
    monkeypatch.setattr(inference, "PROJECT_ROOT", tmp_path)

    tokenizer_path = tmp_path / "tokenizer" / "test.json"
    smaller = Tokenizer(
        models.WordLevel({"[UNK]": 0, "other": 1}, unk_token="[UNK]")
    )
    smaller.save(str(tokenizer_path))

    with pytest.raises(ValueError, match="vocabulary sizes differ"):
        PythonMindInference(make_spec())


def test_inference_reports_missing_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "PROJECT_ROOT", tmp_path)

    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        PythonMindInference(make_spec())
