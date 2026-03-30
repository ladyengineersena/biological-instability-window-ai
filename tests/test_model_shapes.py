from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def test_model_forward_shapes_and_attention_sum() -> None:
    from models.transformer_instability import InstabilityTransformer

    model = InstabilityTransformer(input_dim=1)
    x = torch.randn(2, 12, 1)

    risk, attn = model(x)
    assert risk.shape == (2, 1)
    assert attn.shape == (2, 12, 1)

    # Attention weights should sum to 1 over timesteps for each sample.
    sums = attn.sum(dim=1).squeeze(-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

