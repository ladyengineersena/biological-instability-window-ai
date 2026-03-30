from __future__ import annotations

import numpy as np

from data.synthetic_instability_generator import generate


def test_generate_columns_and_label_window(tmp_path) -> None:
    csv_path = tmp_path / "synthetic.csv"
    df = generate(n_patients=3, timesteps=60, seed=123, output_path=csv_path)

    assert csv_path.exists()
    assert set(df.columns) == {"patient_id", "time", "biomarker_value", "instability_label"}
    assert len(df) == 3 * 60

    # With defaults: instability_window=10 => inclusive duration=11 ones per patient.
    for _, sub in df.groupby("patient_id"):
        assert int(sub["instability_label"].sum()) == 11

    # Label must be integer-like 0/1.
    unique = sorted(df["instability_label"].unique().tolist())
    assert unique == [0, 1]


def test_generate_reproducible_with_seed(tmp_path) -> None:
    csv1 = tmp_path / "a.csv"
    csv2 = tmp_path / "b.csv"

    df1 = generate(n_patients=2, timesteps=60, seed=999, output_path=csv1)
    df2 = generate(n_patients=2, timesteps=60, seed=999, output_path=csv2)

    # Exact equality for integer labels; float values with a tight tolerance.
    np.testing.assert_array_equal(df1["instability_label"].to_numpy(), df2["instability_label"].to_numpy())
    np.testing.assert_allclose(df1["biomarker_value"].to_numpy(), df2["biomarker_value"].to_numpy(), rtol=0, atol=0)
