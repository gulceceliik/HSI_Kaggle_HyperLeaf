# HSI run dashboard

## Install and run on my Mac

Open a terminal, activate the Conda environment you want to use, and run:

```bash
cd /path/to/HSI_Kaggle_HyperLeaf
conda acitvate hyperleaf
python3 -m pip install -r hsi_dashboard/requirements.txt
streamlit run app.py
```

Streamlit opens the dashboard in your browser. The terminal prints a local URL,
usually `http://localhost:8501`. Keep the terminal open while using the app;
press `Ctrl+C` there to stop it.

The app looks for run folders under `runs/` by default, relative to the
`hsi_dashboard` directory. Put the folders downloaded from Kaggle there, or
enter their parent directory in the dashboard's **Runs folder** field.

## Connect from another device on the same Wi-Fi/LAN

Binding the server to `0.0.0.0` lets other devices on your local network reach
it. From the `hsi_dashboard` directory, start it with:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Streamlit prints a **Network URL** in the terminal. Open that URL on another
device connected to the same trusted Wi-Fi/LAN. On macOS, if you need to find
the Mac's Wi-Fi IP yourself, run:

```bash
ipconfig getifaddr en0
```

Then open `http://<Mac-IP>:8501` on the other device, replacing `<Mac-IP>` with
the address printed by the command. If macOS asks whether Python may accept
incoming connections, allow it for your trusted local network. If the page
doesn't load, check that both devices are on the same network and that the
firewall permits the connection.

This server has no authentication. Use this only on a trusted local network;
do not expose port `8501` to the public internet or configure router
port-forwarding for it. Stop the server with `Ctrl+C` when finished.

## Logging runs from a Kaggle notebook

```python
import sys
sys.path.insert(0, "/kaggle/working/hsi_dashboard")
from runlog import log_run

log_run(
    "cnn3d_patch9",
    "3D CNN",
    splits={
        "train": (train_ids, y_train, pred_train),
        "val": (val_ids, y_val, pred_val),
        "test": (test_ids, y_test, pred_test),
    },
    target_names=TARGETS,
    hparams={"lr": 1e-3, "batch": 32},
    history={"train_mse": train_losses, "val_mse": val_losses},
    root="/kaggle/working/runs",
)
```

To download the run folders, zip them in Kaggle:

```bash
cd /kaggle/working && zip -r runs.zip runs
```

Unzip `runs.zip` into `hsi_dashboard/runs/` on your Mac.

## Notes

- Log predictions and targets in their original, unscaled units.
- Test metrics require true test labels. If the competition test set is
  unlabeled, hold out a labeled test split from the training data.
- Compare runs only when they use the same data splits.
