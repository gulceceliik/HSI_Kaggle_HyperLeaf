import torch 
from torch import nn 

class SpectralSpatialCNN2D(nn.Module):
    def __init__(self, num_bands=121):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            nn.Conv2d(num_bands, 32, kernel_size=1), # 1x1 convolution
            nn.ReLU(),
            block(32, 32),
            block(32, 64),
            nn.AdaptiveAvgPool2d(1), # it averages over all the pixels of each feature map, separately for each of the 64 maps.
        )
        self.regressor = nn.Sequential(
            nn.Flatten(), # With a batch of 32 images, the shape after pooling and flattening is (32, 64)
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):   # x: (N, 121, H, W)
        return self.regressor(self.features(x))