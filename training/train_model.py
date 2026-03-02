import sys
import os

# Project root in path so "models" and "data" resolve
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import pandas as pd
from models.transformer_instability import InstabilityTransformer

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(project_root, "data", "synthetic_instability.csv")
df = pd.read_csv(data_path)

def make_sequences(df, seq_len=12):
    X, y = [], []
    for pid in df.patient_id.unique():
        sub = df[df.patient_id == pid]
        vals = sub["biomarker_value"].values
        labels = sub["instability_label"].values
        for i in range(len(vals) - seq_len):
            X.append(vals[i:i+seq_len])
            y.append(labels[i+seq_len])
    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.float32)
    return torch.from_numpy(X_arr).unsqueeze(-1), torch.from_numpy(y_arr)

X, y = make_sequences(df)

model = InstabilityTransformer(input_dim=1)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = torch.nn.BCELoss()

for epoch in range(20):
    optimizer.zero_grad()
    preds, _ = model(X)
    loss = loss_fn(preds.squeeze(), y)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch} | Loss {loss.item():.4f}")

# Save model for analysis
model_path = os.path.join(project_root, "models", "instability_model.pt")
torch.save({"model_state": model.state_dict()}, model_path)
print(f"Model saved to {model_path}")
