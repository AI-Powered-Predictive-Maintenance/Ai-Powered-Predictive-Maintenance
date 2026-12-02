
"""Feed-forward Autoencoder for anomaly detection on engine telemetry."""

import torch
from torch import nn


class Autoencoder(nn.Module):
    """Neural network that learns to reconstruct normal telemetry data."""

    def __init__(self, input_dim, latent_dim=16):
        super().__init__()

        if input_dim <= 0:
            raise ValueError("input_dim must be positive")

        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive")

        hidden_dim = max(32, input_dim * 2)

        # Encoder: compress input features into a latent representation.
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        # Decoder: reconstruct the original input features.
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

    @torch.no_grad()
    def anomaly_score(self, x):
        """Calculate reconstruction MSE for each sample."""
        self.eval()

        reconstructed = self.forward(x)

        scores = torch.mean(
            (x - reconstructed) ** 2,
            dim=1
        )

        return scores

    @torch.no_grad()
    def fit_threshold(self, normal_data, percentile=95):
        """Calibrate an anomaly threshold using normal training data."""
        if not 0 < percentile < 100:
            raise ValueError("percentile must be between 0 and 100")

        scores = self.anomaly_score(normal_data)

        threshold = torch.quantile(
            scores,
            percentile / 100.0
        )

        return threshold.item()

    @torch.no_grad()
    def detect(self, x, threshold):
        """Return anomaly scores and binary anomaly predictions."""
        scores = self.anomaly_score(x)

        predictions = (scores > threshold).int()

        return scores, predictions

    @torch.no_grad()
    def normalized_score(self, x, threshold):
        """Anomaly score scaled to [0, 1): mse / (mse + threshold); 0.5 == threshold."""
        scores = self.anomaly_score(x)

        return scores / (scores + threshold)
