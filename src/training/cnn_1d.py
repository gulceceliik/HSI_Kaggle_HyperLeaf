"""Training helpers for the 1D spectral regression model."""

# reshape
# 1 means the second dimension has size 1.
# -1 means “infer this size from the number of values.”
import math
import time
from pathlib import Path

import torch 
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from early_stopping import EarlyStopping
from torch.utils.data import DataLoader


class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        if patience < 1:
            raise ValueError("patience must be at least 1")
        if min_delta < 0:
            raise ValueError("min_delta cannot be negative")

        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss: float) -> None:
        if not math.isfinite(val_loss):
            raise ValueError(f"Validation loss must be finite, got {val_loss}")

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.early_stop = False
        else:
            self.counter += 1
            self.early_stop = self.counter >= self.patience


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
    num_epochs: int = 100,
    checkpoint_path: str | Path = "best_model.pth",
    patience: int = 5,
    min_delta: float = 0.0,
) -> dict[str, list[float]]:
    if num_epochs < 1:
        raise ValueError("num_epochs must be at least 1")
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise ValueError("Training and validation loaders must not be empty")

    device = next(model.parameters()).device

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

    for epoch in range(num_epochs):
        start_time = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_abs_error = 0.0
        train_count = 0

        for xb, yb in train_loader:
            xb, yb = _prepare_batch(xb, yb, device)
            preds = model(xb)
            if preds.shape != yb.shape:
                raise ValueError(
                    f"Model output shape {tuple(preds.shape)} does not match "
                    f"target shape {tuple(yb.shape)}"
                )

            loss = criterion(preds, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_size = yb.shape[0]
            train_loss_sum += loss.item() * batch_size
            train_abs_error += torch.abs(preds.detach() - yb).sum().item()
            train_count += batch_size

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
                preds = model(xb)
                if preds.shape != yb.shape:
                    raise ValueError(
                        f"Model output shape {tuple(preds.shape)} does not match "
                        f"target shape {tuple(yb.shape)}"
                    )

                loss = criterion(preds, yb)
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
            torch.save(best_state, checkpoint_path)
            print(f"Saved best checkpoint at epoch {epoch + 1}")

        early_stopper(avg_val_loss)
        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Train MSE: {avg_train_loss:.4f} | Val MSE: {avg_val_loss:.4f} | "
            f"Train MAE: {train_mae:.4f} | Val MAE: {val_mae:.4f} | "
            f"Val RMSE: {val_rmse:.4f} | "
            f"Time: {(time.perf_counter() - start_time) / 60:.1f} min"
        )

        if early_stopper.early_stop:
            print("Early stopping triggered.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return history
