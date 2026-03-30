"""Run full pipeline: generate synthetic data -> train model."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate data, train model, and prepare artifacts.")
    parser.add_argument("--n-patients", type=int, default=300)
    parser.add_argument("--timesteps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--seq-len", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-frac", type=float, default=0.8)

    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    os.chdir(project_root)
    sys.path.insert(0, str(project_root))

    csv_path = project_root / "data" / "synthetic_instability.csv"
    model_path = project_root / "models" / "instability_model.pt"
    metrics_path = project_root / "models" / "training_metrics.json"

    print("1. Generating synthetic instability data...")
    from data.synthetic_instability_generator import generate

    generate(
        n_patients=args.n_patients,
        timesteps=args.timesteps,
        seed=args.seed,
        output_path=csv_path,
    )
    print(f"   Done. {csv_path} written.\n")

    print("2. Training model...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "training.train_model",
            "--csv-path",
            str(csv_path),
            "--model-path",
            str(model_path),
            "--metrics-path",
            str(metrics_path),
            "--seq-len",
            str(args.seq_len),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--lr",
            str(args.lr),
            "--train-frac",
            str(args.train_frac),
            "--d-model",
            str(args.d_model),
            "--nhead",
            str(args.nhead),
            "--layers",
            str(args.layers),
            "--seed",
            str(args.seed),
        ],
        check=True,
    )

    print("\n3. Pipeline complete. Run analysis with:")
    print(f"   python -m analysis.instability_profile_analysis --model-path {model_path}")


if __name__ == "__main__":
    main()
