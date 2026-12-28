"""Training helpers for the 1D spectral regression model."""

import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from .early_stopping import EarlyStopping

# for a CNN, the input shape is (N, 1, num_bands): adding a channel dimension.
# where N is the batch size and 
# num_bands is the number of spectral bands.


def _prepare_batch(xb: torch.Tensor, yb: torch.Tensor, device: torch.device):
    if xb.ndim == 2: # input (N, 204)
        xb = xb.unsqueeze(1) # becomes (N, 1, 204) where N is batch size, 1 is input channel, and 204 is number of bands
    if xb.ndim != 3 or xb.shape[1] != 1:
        raise ValueError(
            f"Expected spectra shaped (N, 1, bands), got {tuple(xb.shape)}"
        )

    xb = xb.to(device=device, dtype=torch.float32)
    yb = yb.to(device=device, dtype=torch.float32).reshape(-1, 1) # makes the targets shape (N,1)
    if xb.shape[0] != yb.shape[0]:
        raise ValueError("Input and target batch sizes do not match")
    return xb, yb


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    scheduler: ReduceLROnPlateau | None = None,
    num_epochs: int = 50,
    checkpoint_path: str | Path = "best_model.pth",
    patience: int = 5,
    min_delta: float = 0.0,
    *,
    y_mean: float,
    y_std: float,
) -> dict[str, list[float]]:
    if num_epochs < 1:
        raise ValueError("num_epochs must be at least 1")
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise ValueError("Training and validation loaders must not be empty")
    if not math.isfinite(y_mean):
        raise ValueError("y_mean must be finite")
    if not math.isfinite(y_std) or y_std <= 0:
        raise ValueError("y_std must be finite and greater than zero")

    device = next(model.parameters()).device
    y_mean_tensor = torch.tensor(y_mean, dtype=torch.float32, device=device)
    y_std_tensor = torch.tensor(y_std, dtype=torch.float32, device=device)

    early_stopper = EarlyStopping(patience=patience, min_delta=min_delta)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_state = None
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_mae": [],
        "val_mae": [],
        "val_rmse": [],
    }

    print(
        f"Starting training on {device} | epochs: {num_epochs} | "
        f"train batches: {len(train_loader)} | validation batches: {len(val_loader)}",
        flush=True,
    )

    for epoch in range(num_epochs):
        start_time = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_abs_error = 0.0
        train_count = 0
        progress_interval = max(1, len(train_loader) // 5)

        print(f"Epoch {epoch + 1}/{num_epochs}: training", flush=True)

        for batch_index, (xb, yb) in enumerate(train_loader, start=1):
            xb, yb = _prepare_batch(xb, yb, device)
            scaled_yb = (yb - y_mean_tensor) / y_std_tensor
            scaled_preds = model(xb)
            if scaled_preds.shape != scaled_yb.shape:
                raise ValueError(
                    f"Model output shape {tuple(scaled_preds.shape)} does not match "
                    f"target shape {tuple(scaled_yb.shape)}"
                )

            loss = criterion(scaled_preds, scaled_yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_size = yb.shape[0]
            train_loss_sum += loss.item() * batch_size
            preds = scaled_preds.detach() * y_std_tensor + y_mean_tensor
            train_abs_error += torch.abs(preds - yb).sum().item()
            train_count += batch_size

            if batch_index % progress_interval == 0 or batch_index == len(train_loader):
                print(
                    f"  Training batch {batch_index}/{len(train_loader)} "
                    f"| loss: {loss.item():.4f}",
                    flush=True,
                )

        avg_train_loss = train_loss_sum / train_count
        train_mae = train_abs_error / train_count

        model.eval()
        val_loss_sum = 0.0
        val_abs_error = 0.0
        val_squared_error = 0.0
        val_count = 0

        with torch.inference_mode():
            for xb, yb in val_loader:
                xb, yb = _prepare_batch(xb, yb, device)
                scaled_yb = (yb - y_mean_tensor) / y_std_tensor
                scaled_preds = model(xb)
                if scaled_preds.shape != scaled_yb.shape:
                    raise ValueError(
                        f"Model output shape {tuple(scaled_preds.shape)} does not match "
                        f"target shape {tuple(scaled_yb.shape)}"
                    )

                loss = criterion(scaled_preds, scaled_yb)
                preds = scaled_preds * y_std_tensor + y_mean_tensor
                errors = preds - yb
                batch_size = yb.shape[0]
                val_loss_sum += loss.item() * batch_size
                val_abs_error += torch.abs(errors).sum().item()
                val_squared_error += torch.square(errors).sum().item()
                val_count += batch_size

        avg_val_loss = val_loss_sum / val_count
        val_mae = val_abs_error / val_count
        val_rmse = math.sqrt(val_squared_error / val_count)

        if scheduler is not None:
            scheduler.step(avg_val_loss)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)
        history["val_rmse"].append(val_rmse)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            torch.save(
                {
                    "model_state_dict": best_state,
                    "y_mean": y_mean,
                    "y_std": y_std,
                },
                checkpoint_path,
            )
            print(f"Saved best checkpoint at epoch {epoch + 1}", flush=True)

        early_stopper(avg_val_loss)
        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Train scaled MSE: {avg_train_loss:.4f} | "
            f"Val scaled MSE: {avg_val_loss:.4f} | "
            f"Train MAE: {train_mae:.4f} | Val MAE: {val_mae:.4f} | "
            f"Val RMSE: {val_rmse:.4f} | "
            f"Time: {(time.perf_counter() - start_time) / 60:.1f} min",
            flush=True,
        )

        if early_stopper.early_stop:
            print("Early stopping triggered.", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return history
