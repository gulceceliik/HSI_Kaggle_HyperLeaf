"""Read run folders and compute metrics."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_runs(root):
    runs, errors = {}, []
    for meta_path in sorted(Path(root).glob("*/meta.json")):
        folder = meta_path.parent
        try:
            meta = json.loads(meta_path.read_text())
            preds = pd.read_csv(folder / "predictions.csv")
            hist_path = folder / "history.csv"
            history = pd.read_csv(hist_path) if hist_path.exists() else None
            runs[folder.name] = {**meta, "preds": preds, "history": history}
        except Exception as e:
            errors.append(f"{folder.name}: {e}")
    return runs, errors


def metrics(runs):
    rows = []
    for run_id, run in runs.items():
        p = run["preds"].dropna(subset=["y_true"])  # unlabeled rows are skipped
        for (split, target), g in p.groupby(["split", "target"]):
            mse = float(np.mean((g.y_true - g.y_pred) ** 2))  # NaN preds stay visible
            if g.y_pred.isna().any():
                mse = np.nan
            rows.append({"run_id": run_id, "run": run["name"],
                         "model": run["model_type"], "split": split,
                         "target": target, "n": len(g),
                         "MSE": mse, "RMSE": np.sqrt(mse)})
    return pd.DataFrame(rows)
