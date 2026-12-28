"""Write fake runs to demo_runs/ so you can try the dashboard."""
import numpy as np
from runlog import log_run

rng = np.random.default_rng(0)
for name, kind, noise in [("pls_10", "PLS", .5), ("cnn1d", "1D CNN", .35),
                          ("cnn2d", "2D CNN", .3), ("cnn3d", "3D CNN", .25)]:
    splits = {}
    for split, n, k in [("train", 200, .8), ("val", 50, 1), ("test", 50, 1.1)]:
        y = rng.normal(0, 1, (n, 2))
        splits[split] = (np.arange(n), y, y + rng.normal(0, noise * k, y.shape))
    hist = None
    if kind != "PLS":
        e = np.arange(30)
        hist = {"train_mse": np.exp(-e / 8) + noise**2 * .6,
                "val_mse": np.exp(-e / 8) + noise**2}
    log_run(name, kind, splits, ["target_a", "target_b"], {"lr": 1e-3},
            hist, root="demo_runs")
