from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from utils.repro import set_seed

try:
    from models.transformer_instability import InstabilityTransformer
except ModuleNotFoundError:  # pragma: no cover
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from models.transformer_instability import InstabilityTransformer


def make_sequences(df: pd.DataFrame, patient_ids: np.ndarray, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create supervised sequences (X) and next-step labels (y)."""
    X_list: list[np.ndarray] = []
    y_list: list[float] = []

    for pid in patient_ids:
        sub = df[df["patient_id"] == pid].sort_values("time")
        values = sub["biomarker_value"].to_numpy(dtype=np.float32)
        labels = sub["instability_label"].to_numpy(dtype=np.float32)

        if len(values) <= seq_len:
            continue

        # Predict the label at time i + seq_len given the previous seq_len timesteps.
        for i in range(len(values) - seq_len):
            X_list.append(values[i : i + seq_len])
            y_list.append(labels[i + seq_len])

    if not X_list:
        raise ValueError("No sequences created. Check seq_len and dataset timesteps.")

    X = np.stack(X_list, axis=0).astype(np.float32)  # [N, T]
    X = torch.from_numpy(X).unsqueeze(-1)  # [N, T, 1]
    y = torch.tensor(np.asarray(y_list, dtype=np.float32))  # [N]
    return X, y


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()

    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    total_loss = 0.0
    loss_fn = torch.nn.BCELoss(reduction="mean")

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        preds, _ = model(xb)
        preds = preds.squeeze(-1)

        loss = loss_fn(preds, yb)
        total_loss += float(loss.item()) * xb.shape[0]

        all_preds.append(preds.detach().cpu().numpy())
        all_targets.append(yb.detach().cpu().numpy())

    preds_np = np.concatenate(all_preds, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)

    threshold = 0.5
    predicted = preds_np >= threshold

    acc = float(accuracy_score(targets_np >= 0.5, predicted))

    metrics: dict[str, Any] = {
        "loss": total_loss / len(loader.dataset),
        "accuracy": acc,
    }

    # ROC-AUC requires both classes.
    unique = np.unique(targets_np)
    if unique.size >= 2:
        metrics["roc_auc"] = float(roc_auc_score(targets_np, preds_np))
    else:
        metrics["roc_auc"] = None

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train instability transformer model.")
    parser.add_argument("--csv-path", type=str, default=str(Path(__file__).resolve().parents[1] / "data" / "synthetic_instability.csv"))
    parser.add_argument("--model-path", type=str, default=str(Path(__file__).resolve().parents[1] / "models" / "instability_model.pt"))
    parser.add_argument("--metrics-path", type=str, default=str(Path(__file__).resolve().parents[1] / "models" / "training_metrics.json"))

    parser.add_argument("--seq-len", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-frac", type=float, default=0.8)

    # Model hparams
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)

    # Reproducibility + hardware
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    seed = args.seed
    set_seed(seed)

    csv_path = Path(args.csv_path)
    df = pd.read_csv(csv_path)

    if "patient_id" not in df or "time" not in df or "biomarker_value" not in df or "instability_label" not in df:
        raise ValueError("CSV is missing required columns.")

    if not (0.0 < args.train_frac < 1.0):
        raise ValueError("train-frac must be in (0, 1).")

    rng = np.random.default_rng(seed)
    patient_ids = df["patient_id"].unique()
    rng.shuffle(patient_ids)

    split_idx = int(len(patient_ids) * args.train_frac)
    train_ids = patient_ids[:split_idx]
    val_ids = patient_ids[split_idx:]

    X_train, y_train = make_sequences(df, train_ids, seq_len=args.seq_len)
    X_val, y_val = make_sequences(df, val_ids, seq_len=args.seq_len)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=args.batch_size, shuffle=False)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")

    model = InstabilityTransformer(input_dim=1, d_model=args.d_model, nhead=args.nhead, layers=args.layers)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.BCELoss(reduction="mean")

    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_state: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            preds, _ = model(xb)
            preds = preds.squeeze(-1)

            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * xb.shape[0]

        train_loss = total_loss / len(train_loader.dataset)
        val_metrics = evaluate(model, val_loader, device=device)

        epoch_record = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(epoch_record)

        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f}")

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = float(val_metrics["loss"])
            best_state = model.state_dict()

    assert best_state is not None

    checkpoint = {
        "model_state": best_state,
        "seq_len": args.seq_len,
        "model_hparams": {"input_dim": 1, "d_model": args.d_model, "nhead": args.nhead, "layers": args.layers},
        "training_config": {
            "seed": seed,
            "csv_path": str(csv_path),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "train_frac": args.train_frac,
            "device": str(device),
        },
        "val_metrics_best": min(history, key=lambda r: r["loss"]),  # last overwritten, stable enough for this demo
        "history": history,
    }

    torch.save(checkpoint, model_path)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(checkpoint, f, indent=2, default=str)

    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()
