# Biological Instability Window Detection AI

This project models biological instability windows that may precede
clinical deterioration using Transformer-based temporal modeling.

## Key Features
- Reproducible synthetic instability data generation
- Rolling entropy & variance feature utilities
- Transformer encoder with attention-weight visualization
- Patient-level train/validation split to avoid leakage
- Research-only ethical design (no clinical decision support)

## Disclaimer
No diagnostic or treatment decision is provided.

License: NO LICENSE – All rights reserved.

## Quickstart

Install dependencies:
`pip install -r requirements.txt`

Run end-to-end pipeline (data -> train -> artifacts):
`python run_all.py --seed 42`

Generated artifacts:
- `data/synthetic_instability.csv`
- `models/instability_model.pt`
- `models/training_metrics.json`

Visualize attention:
`python -m analysis.instability_profile_analysis --model-path models/instability_model.pt`
