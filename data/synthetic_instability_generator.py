from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def generate(
    n_patients: int = 300,
    timesteps: int = 60,
    output_path: Optional[str | Path] = None,
    seed: Optional[int] = None,
    instability_window: int = 10,
    baseline_range: tuple[float, float] = (0.4, 0.6),
    noise_scale_normal: float = 0.01,
    noise_scale_instability: float = 0.08,
) -> pd.DataFrame:
    """Generate a synthetic dataset with an instability window.

    Label is 1 during the inclusive interval:
    ``[instability_phase, instability_phase + instability_window]``.
    """
    if n_patients <= 0:
        raise ValueError("n_patients must be > 0")
    if timesteps <= 0:
        raise ValueError("timesteps must be > 0")
    if instability_window < 0:
        raise ValueError("instability_window must be >= 0")
    if instability_window + 1 > timesteps:
        raise ValueError("instability_window is too large for the given timesteps")

    if output_path is None:
        output_path = Path(__file__).resolve().parents[1] / "data" / "synthetic_instability.csv"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    rows: list[list[float | int]] = []
    duration = instability_window + 1  # inclusive window length

    # Phase range chosen so the instability window always fits inside [0, timesteps-1].
    # For default timesteps=60, instability_window=10 => phase in [30, 49].
    phase_min = max(0, timesteps // 2)
    phase_max_inclusive = max(phase_min, timesteps - duration)

    for pid in range(n_patients):
        baseline = float(rng.uniform(baseline_range[0], baseline_range[1]))
        instability_phase = int(rng.integers(phase_min, phase_max_inclusive + 1))

        for t in range(timesteps):
            is_instability = instability_phase <= t <= instability_phase + instability_window
            noise_scale = noise_scale_instability if is_instability else noise_scale_normal
            value = baseline + float(rng.normal(0.0, noise_scale))
            rows.append([pid, t, value, int(is_instability)])

    df = pd.DataFrame(rows, columns=["patient_id", "time", "biomarker_value", "instability_label"])
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic instability dataset.")
    parser.add_argument("--n-patients", type=int, default=300)
    parser.add_argument("--timesteps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--instability-window", type=int, default=10)
    args = parser.parse_args()

    generate(
        n_patients=args.n_patients,
        timesteps=args.timesteps,
        output_path=args.output_path,
        seed=args.seed,
        instability_window=args.instability_window,
    )
