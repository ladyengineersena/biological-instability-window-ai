from __future__ import annotations

import torch
import torch.nn as nn


class InstabilityTransformer(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4, layers: int = 3):
        super().__init__()
        self.d_model = d_model

        self.embedding = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)

        # Produce attention weights per timestep: [B, T, 1] then normalize over T.
        self.attention = nn.Linear(d_model, 1)
        self.output = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Float tensor of shape [B, T, input_dim]
        Returns:
            instability_risk: [B, 1] probabilities
            attn: [B, T, 1] attention weights that sum to 1 over T
        """
        x = self.embedding(x)
        encoded = self.encoder(x)

        attn = torch.softmax(self.attention(encoded), dim=1)
        context = (attn * encoded).sum(dim=1)

        instability_risk = self.sigmoid(self.output(context))
        return instability_risk, attn
