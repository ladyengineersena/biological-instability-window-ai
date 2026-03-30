from __future__ import annotations

import numpy as np
from scipy.stats import entropy


def rolling_variance(signal: np.ndarray, window: int = 5) -> np.ndarray:
    """Compute rolling variance over a 1D signal."""
    signal = np.asarray(signal)
    if window <= 0:
        raise ValueError("window must be > 0")
    if signal.shape[0] < window:
        return np.array([], dtype=float)

    values = [np.var(signal[i : i + window]) for i in range(signal.shape[0] - window + 1)]
    return np.asarray(values, dtype=float)


def rolling_entropy(signal: np.ndarray, window: int = 5, bins: int = 5) -> np.ndarray:
    """Compute rolling Shannon entropy using a histogram (probabilities normalized)."""
    signal = np.asarray(signal)
    if window <= 0:
        raise ValueError("window must be > 0")
    if signal.shape[0] < window:
        return np.array([], dtype=float)

    ent: list[float] = []
    for i in range(signal.shape[0] - window + 1):
        # Use counts, then normalize to probabilities for entropy.
        counts, _ = np.histogram(signal[i : i + window], bins=bins, density=False)
        probs = counts.astype(float) + 1e-6
        probs /= probs.sum()
        ent.append(float(entropy(probs)))
    return np.asarray(ent, dtype=float)
