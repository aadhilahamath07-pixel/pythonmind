import torch

from core.self_attention import CausalSelfAttention
from core.transformer_block import TransformerBlock


def test_causal_attention_preserves_shape():
    module = CausalSelfAttention(embedding_dim=16, num_heads=4, dropout=0.0)
    output = module(torch.randn(2, 6, 16))
    assert output.shape == (2, 6, 16)


def test_future_tokens_do_not_change_earlier_attention_outputs():
    torch.manual_seed(7)
    module = CausalSelfAttention(embedding_dim=16, num_heads=4, dropout=0.0)
    module.eval()

    original = torch.randn(1, 6, 16)
    modified = original.clone()
    modified[:, 4:, :] += 100.0

    original_output = module(original)
    modified_output = module(modified)

    torch.testing.assert_close(
        original_output[:, :4, :],
        modified_output[:, :4, :],
    )


def test_transformer_block_passes_dropout_to_attention():
    block = TransformerBlock(embedding_dim=16, num_heads=4, dropout=0.25)
    assert block.attention.attention_dropout.p == 0.25
