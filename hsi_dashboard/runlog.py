"""Save one training run as runs/<run_id>/. Only needs numpy and pandas."""
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def log_run(name, model_type, splits, target_names, hparams=None, history=None,
            root="runs"):
    """
    splits:  {"train": (ids, y_true, y_pred), "val": (...), "test": (...)}
             arrays shaped (n,) or (n, n_targets), in original (unscaled) units
    history: optional {"train_mse": [...], "val_mse": [...]}, one value per epoch
    """
    stamp = datetime.now()
    safe = re.sub(r"[^\w-]+", "_", name)
    out = Path(root) / f"{stamp:%Y%m%d-%H%M%S-%f}_{safe}"
    out.mkdir(parents=True)

    frames = []
    for split, (ids, y_true, y_pred) in splits.items():
        ids = np.asarray(ids)
        y_true = np.asarray(y_true, dtype=float).reshape(len(ids), -1)
        y_pred = np.asarray(y_pred, dtype=float).reshape(len(ids), -1)
        if y_true.shape != y_pred.shape or y_true.shape[1] != len(target_names):
            raise ValueError(f"{split}: shapes do not match the targets")
        for j, target in enumerate(target_names):
            frames.append(pd.DataFrame({
                "sample_id": ids, "split": split, "target": target,
                "y_true": y_true[:, j], "y_pred": y_pred[:, j]}))
    pd.concat(frames).to_csv(out / "predictions.csv", index=False)

    if history:
        h = pd.DataFrame(history)
        h.insert(0, "epoch", range(1, len(h) + 1))
        h.to_csv(out / "history.csv", index=False)

    meta = {"name": name, "model_type": model_type, "hparams": hparams or {},
            "created": stamp.isoformat(timespec="seconds")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return out
