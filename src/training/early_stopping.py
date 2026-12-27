import math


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
