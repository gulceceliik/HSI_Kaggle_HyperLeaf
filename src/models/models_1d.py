import torch
from torch import nn

# (121,H,W) --> (121)
# average the pixel values across the spatial dimensions 
# the resulting input is one average spectrum representing the entire leaf.

def prepare_1d_input(cube, mask):
    if cube.ndim != 3:
        raise ValueError("cube must have shape (bands, height, width)")
    if mask.shape != cube.shape[1:]:
        raise ValueError("mask shape must match the cube's spatial dimensions")
    if not mask.any():
        raise ValueError("mask contains no foreground pixels")

    oned_spectrum = cube[:, mask].mean(axis=1)
    return oned_spectrum


class SpectralCNN1D(nn.Module):
    """1D CNN regressor for input shaped (N, 1, num_bands)."""

    def __init__(self, num_bands=121):
        super().__init__()
        self.num_bands = num_bands

        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != 1 or x.shape[2] != self.num_bands:
            raise ValueError(
                f"Expected input shape (N, 1, {self.num_bands}), "
                f"got {tuple(x.shape)}"
            )

        return self.regressor(self.features(x))
