import numpy as np
import pandas as pd
import os

def generate(n_patients=300, timesteps=60, output_path=None):
    if output_path is None:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_path = os.path.join(base, "data", "synthetic_instability.csv")

    rows = []

    for pid in range(n_patients):
        baseline = np.random.uniform(0.4, 0.6)
        instability_phase = np.random.randint(30, 50)

        for t in range(timesteps):
            noise_scale = 0.01

            # Instability window
            if instability_phase <= t <= instability_phase + 10:
                noise_scale = 0.08

            value = baseline + np.random.normal(0, noise_scale)

            rows.append([pid, t, value, int(instability_phase <= t <= instability_phase + 10)])

    df = pd.DataFrame(rows, columns=[
        "patient_id",
        "time",
        "biomarker_value",
        "instability_label"
    ])

    df.to_csv(output_path, index=False)
    return df

if __name__ == "__main__":
    generate()
