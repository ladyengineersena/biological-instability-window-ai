from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    """Set seeds for common RNGs to improve reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Best-effort determinism (may reduce performance).
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        # Torch may not be installed in some environments (e.g. lightweight CI).
        pass

