import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import matplotlib.pyplot as plt
from models.transformer_instability import InstabilityTransformer

def plot_attention(attn):
    weights = attn.squeeze().detach().numpy()
    plt.plot(weights)
    plt.xlabel("Time")
    plt.ylabel("Attention Weight")
    plt.title("Instability Window Attention Focus")
    plt.show()

if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(project_root, "models", "instability_model.pt")
    if os.path.exists(model_path):
        model = InstabilityTransformer(input_dim=1)
        ckpt = torch.load(model_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        # Dummy sequence for attention viz
        x = torch.randn(1, 12, 1)
        with torch.no_grad():
            _, attn = model(x)
        plot_attention(attn)
    else:
        print("Run training first to generate instability_model.pt")
