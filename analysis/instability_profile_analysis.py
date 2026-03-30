from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score

try:
    from models.transformer_instability import InstabilityTransformer
except ModuleNotFoundError:  # pragma: no cover
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from models.transformer_instability import InstabilityTransformer


def plot_attention(weights: np.ndarray, title: str, save_path: Optional[Path] = None) -> None:
    plt.figure(figsize=(8, 3))
    plt.plot(weights)
    plt.xlabel("Relative time index")
    plt.ylabel("Attention weight")
    plt.title(title)
    plt.tight_layout()
    if save_path is None:
        plt.show()
    else:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)


@torch.no_grad()
def make_sequences(df: pd.DataFrame, seq_len: int, patient_ids: Optional[np.ndarray] = None) -> tuple[torch.Tensor, torch.Tensor]:
    if patient_ids is None:
        patient_ids = df["patient_id"].unique()

    X_list: list[np.ndarray] = []
    y_list: list[float] = []

    for pid in patient_ids:
        sub = df[df["patient_id"] == pid].sort_values("time")
        values = sub["biomarker_value"].to_numpy(dtype=np.float32)
        labels = sub["instability_label"].to_numpy(dtype=np.float32)

        if len(values) <= seq_len:
            continue

        for i in range(len(values) - seq_len):
            X_list.append(values[i : i + seq_len])
            y_list.append(labels[i + seq_len])

    if not X_list:
        raise ValueError("No sequences created. Check seq_len and dataset timesteps.")

    X = np.stack(X_list, axis=0).astype(np.float32)
    X = torch.from_numpy(X).unsqueeze(-1)  # [N, T, 1]
    y = torch.tensor(np.asarray(y_list, dtype=np.float32))  # [N]
    return X, y


@torch.no_grad()
def evaluate_all(model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor, device: torch.device) -> dict[str, float | None]:
    model.eval()
    X = X.to(device)
    y = y.to(device)

    preds, _ = model(X)
    preds = preds.squeeze(-1).detach().cpu().numpy()
    y_np = y.detach().cpu().numpy()

    predicted = preds >= 0.5
    acc = float(accuracy_score(y_np >= 0.5, predicted))

    unique = np.unique(y_np)
    if unique.size >= 2:
        roc_auc = float(roc_auc_score(y_np, preds))
    else:
        roc_auc = None

    return {"accuracy": acc, "roc_auc": roc_auc}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze trained instability model.")
    parser.add_argument(
        "--csv-path",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "synthetic_instability.csv"),
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "models" / "instability_model.pt"),
    )
    parser.add_argument("--seq-len", type=int, default=None, help="Override seq_len from checkpoint.")
    parser.add_argument("--patient-id", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=None, help="Sequence start index within the patient timeline.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--save-plot", type=str, default=None, help="If set, saves attention plot instead of showing it.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    ckpt = torch.load(model_path, map_location="cpu")
    model_hparams = ckpt.get("model_hparams", {"input_dim": 1, "d_model": 64, "nhead": 4, "layers": 3})
    ckpt_seq_len = int(ckpt.get("seq_len", 12))
    seq_len = args.seq_len if args.seq_len is not None else ckpt_seq_len

    model = InstabilityTransformer(
        input_dim=int(model_hparams.get("input_dim", 1)),
        d_model=int(model_hparams.get("d_model", 64)),
        nhead=int(model_hparams.get("nhead", 4)),
        layers=int(model_hparams.get("layers", 3)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")
    model.to(device)

    df = pd.read_csv(csv_path)

    # Pick a patient for attention visualization.
    patient_ids = df["patient_id"].unique()
    if args.patient_id is None:
        patient_id = int(patient_ids[0])
    else:
        patient_id = int(args.patient_id)

    sub = df[df["patient_id"] == patient_id].sort_values("time")
    values = sub["biomarker_value"].to_numpy(dtype=np.float32)
    if len(values) <= seq_len:
        raise ValueError(f"Patient {patient_id} has too few timesteps for seq_len={seq_len}")

    rng = np.random.default_rng(args.seed)
    max_start = len(values) - seq_len - 1
    if args.start_index is None:
        start_index = int(rng.integers(0, max_start + 1))
    else:
        start_index = int(args.start_index)
    start_index = max(0, min(start_index, max_start))

    x = torch.from_numpy(values[start_index : start_index + seq_len]).unsqueeze(0).unsqueeze(-1).to(device)
    _, attn = model(x)

    weights = attn.squeeze(0).squeeze(-1).detach().cpu().numpy()  # [T]
    plot_title = f"Patient {patient_id} attention (start_index={start_index}, seq_len={seq_len})"
    save_path = Path(args.save_plot) if args.save_plot else None
    plot_attention(weights, plot_title, save_path=save_path)

    # Quick evaluation over all sequences (informative sanity check).
    X_all, y_all = make_sequences(df, seq_len=seq_len)
    metrics = evaluate_all(model, X_all, y_all, device=device)
    print(f"Eval metrics over all sequences: accuracy={metrics['accuracy']:.4f} roc_auc={metrics['roc_auc']}")


if __name__ == "__main__":
    main()
