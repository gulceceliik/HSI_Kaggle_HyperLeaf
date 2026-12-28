# HSI run dashboard

    pip install -r requirements.txt
    python make_demo.py          # optional fake data
    streamlit run app.py         # set "Runs folder" to demo_runs to see it

## Logging from your Kaggle notebook

    import sys; sys.path.insert(0, "/kaggle/working/hsi_dashboard")
    from runlog import log_run

    log_run("cnn3d_patch9", "3D CNN",
            splits={"train": (train_ids, y_train, pred_train),
                    "val":   (val_ids, y_val, pred_val),
                    "test":  (test_ids, y_test, pred_test)},
            target_names=TARGETS,
            hparams={"lr": 1e-3, "batch": 32},
            history={"train_mse": train_losses, "val_mse": val_losses},
            root="/kaggle/working/runs")

Then zip and download:  !cd /kaggle/working && zip -r runs.zip runs
Unzip next to app.py on your computer.

## Notes
- Undo any target scaling before logging, or errors will be in scaled units.
- Test metrics need true values. If the competition test set has no labels,
  hold out your own test split from the training data.
- Compare runs only if they used the same splits.
