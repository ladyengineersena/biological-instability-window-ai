from __future__ import annotations

import numpy as np

from features.instability_metrics import rolling_entropy, rolling_variance


def test_rolling_variance_and_entropy_shapes() -> None:
    signal = np.arange(10, dtype=float)
    window = 5

    rv = rolling_variance(signal, window=window)
    re = rolling_entropy(signal, window=window, bins=5)

    # Correct sliding window count: len - window + 1
    assert rv.shape == (10 - window + 1,)
    assert re.shape == (10 - window + 1,)

    assert np.all(rv >= 0)
    assert np.all(re >= 0)


def test_rolling_entropy_constant_signal_is_small() -> None:
    # A constant window should have a near-degenerate histogram => low entropy.
    signal = np.ones(12, dtype=float)
    ent = rolling_entropy(signal, window=6, bins=5)
    assert ent.shape == (12 - 6 + 1,)
    assert float(ent.max()) < 1.0
