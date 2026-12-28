# HSI_Kaggle_HyperLeaf

Code and experiment outputs for working with the HyperLeaf2024 hyperspectral
leaf dataset. The dataset contains 2,410 SpecimIQ images (48 × 352 × 204 pixels
across 400–1000 nm) and continuous regression targets such as Grain Weight,
Stomatal Conductance (Gsw), and Photosystem II efficiency (PhiPS2). Raw dataset
files are provided separately through Kaggle; they are not stored in this
repository.

## Repository layout

- [`src/preprocessing/`](src/preprocessing/) — cube preprocessing, including
  background masking, wavelength trimming, SNV, Savitzky–Golay derivatives,
  and the preprocessing pipeline.
- [`src/models/`](src/models/) — model definitions and factories for 1D/2D/3D
  CNNs and classical spectral regression models.
- [`src/training/`](src/training/) — training and evaluation code for the 1D
  CNN and classical models, plus early stopping.
- [`hsi_dashboard/`](hsi_dashboard/) — Streamlit dashboard, run logging and
  loading code, demo data generator, and dashboard-specific dependencies.
  See its [README](hsi_dashboard/README.md) for launch and network connection
  instructions.
- [`runs/`](runs/) — experiment output, organized into one subfolder per run.
  A run may contain `meta.json` (run details), `predictions.csv` (true and
  predicted values by sample and split), `history.csv` (optional per-epoch
  training metrics), and saved model weights.
- [`checkpoints/`](checkpoints/) — saved model checkpoints, such as the best
  1D CNN weights.

At the repository root, [`environment.yml`](environment.yml) describes the
Conda environment. [`hyperleaf_layout.py`](hyperleaf_layout.py) is a standalone
script for exploring 5D HyperLeaf data layouts for compression.

## Run the dashboard

From the repository root:

```bash
cd hsi_dashboard
streamlit run app.py
```

By default, the dashboard looks for a `runs/` folder relative to its working
directory. Use the dashboard's **Runs folder** field to point it at another
directory of run subfolders. For dependency installation and access from
another device on your local network, see
[`hsi_dashboard/README.md`](hsi_dashboard/README.md).
