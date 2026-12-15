import pytest
import torch

from core.model import PythonMindModel


def make_model():
    return PythonMindModel(
        vocab_size=32,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        max_seq_length=12,
        dropout=0.0,
    )


def test_model_returns_next_token_logits_with_expected_shape():
    model = make_model().eval()
    input_ids = torch.randint(0, 32, (2, 7))

    with torch.no_grad():
        logits = model(input_ids)

    assert logits.shape == (2, 7, 32)
    assert torch.isfinite(logits).all()


def test_model_supports_single_token_and_maximum_context():
    model = make_model().eval()

    with torch.no_grad():
        single = model(torch.tensor([[1]]))
        maximum = model(torch.randint(0, 32, (1, 12)))

    assert single.shape == (1, 1, 32)
    assert maximum.shape == (1, 12, 32)


def test_model_rejects_context_longer_than_configured_limit():
    model = make_model()
    input_ids = torch.randint(0, 32, (1, 13))

    with pytest.raises(ValueError, match="maximum sequence length"):
        model(input_ids)


def test_model_parameters_receive_finite_gradients():
    model = make_model().train()
    input_ids = torch.randint(0, 32, (2, 6))

    loss = model(input_ids).square().mean()
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
