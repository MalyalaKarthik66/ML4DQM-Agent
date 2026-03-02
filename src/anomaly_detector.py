"""
Autoencoder-based Anomaly Detection
Detects anomalies by reconstruction error from a trained autoencoder
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Tuple, List
from config import AUTOENCODER_CONFIG


class SimpleAutoencoder(nn.Module):
    """
    Simple autoencoder for detecting anomalies in detector histograms.
    
    Architecture:
    - Encoder: Compresses histogram data to low-dimensional latent representation
    - Decoder: Reconstructs histogram from latent representation
    
    Intuition: Normal data compresses/decompresses well. Anomalies have high reconstruction error.
    """
    
    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 32,
        latent_dim: int = 8,
    ):
        """
        Initialize autoencoder layers.
        
        Args:
            input_dim: Size of flattened histogram input
            hidden_dim: Intermediate layer size
            latent_dim: Bottleneck (latent) dimension
        """
        super(SimpleAutoencoder, self).__init__()
        
        # Encoder: histogram -> hidden -> latent
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        
        # Decoder: latent -> hidden -> histogram
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.ReLU(),  # Ensure non-negative outputs
        )
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent representation"""
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to reconstruction"""
        return self.decoder(z)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: encode and decode"""
        latent = self.encode(x)
        reconstruction = self.decode(latent)
        return reconstruction, latent


class AnomalyDetector:
    """
    Detects anomalies in detector data using reconstruction error.
    """
    
    def __init__(self, device: str = "cpu"):
        """
        Initialize anomaly detector.
        
        Args:
            device: "cpu" or "cuda"
        """
        self.device = device
        
        # Initialize model
        self.model = SimpleAutoencoder(
            input_dim=AUTOENCODER_CONFIG["input_dim"],
            hidden_dim=AUTOENCODER_CONFIG["hidden_dim"],
            latent_dim=AUTOENCODER_CONFIG["latent_dim"],
        ).to(device)
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=AUTOENCODER_CONFIG["learning_rate"],
        )
        
        # Reconstruction error statistics (for normalization)
        self.mean_error = 0.0
        self.std_error = 1.0
        self.is_trained = False
        
    def _flatten_batch(self, batch: np.ndarray) -> np.ndarray:
        """
        Flatten detector data for autoencoder.
        Input shape: (batch_size, n_channels, hist_bins)
        Output shape: (batch_size, n_channels * hist_bins)
        """
        batch_size = batch.shape[0]
        return batch.reshape(batch_size, -1)
    
    def train(self, train_data: np.ndarray, verbose: bool = True) -> List[float]:
        """
        Train autoencoder on clean data.
        
        Args:
            train_data: Training samples, shape (n_samples, n_channels, hist_bins)
            verbose: Print training progress
            
        Returns:
            List of epoch losses
        """
        # Flatten data
        flat_data = self._flatten_batch(train_data)
        
        # Convert to torch tensors
        flat_data = torch.FloatTensor(flat_data).to(self.device)
        
        # Create data loader
        dataset = TensorDataset(flat_data)
        loader = DataLoader(
            dataset,
            batch_size=AUTOENCODER_CONFIG["batch_size"],
            shuffle=True,
        )
        
        # Training loop
        losses = []
        self.model.train()
        
        for epoch in range(AUTOENCODER_CONFIG["epochs"]):
            epoch_loss = 0.0
            for batch in loader:
                batch_x = batch[0]
                
                # Forward pass
                self.optimizer.zero_grad()
                reconstruction, _ = self.model(batch_x)
                
                # MSE loss (reconstruction error)
                loss = nn.functional.mse_loss(reconstruction, batch_x)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(loader)
            losses.append(avg_loss)
            
            if verbose and (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch + 1}/{AUTOENCODER_CONFIG['epochs']}, Loss: {avg_loss:.6f}")
        
        # Compute error statistics on training data for later normalization
        self._compute_error_statistics(train_data)
        
        self.is_trained = True
        return losses
    
    def _compute_error_statistics(self, data: np.ndarray):
        """Compute mean and std of reconstruction errors on training data"""
        with torch.no_grad():
            flat_data = torch.FloatTensor(self._flatten_batch(data)).to(self.device)
            reconstructions, _ = self.model(flat_data)
            
            # Compute per-sample MSE
            errors = torch.mean((reconstructions - flat_data) ** 2, dim=1)
            errors = errors.cpu().numpy()
            
            self.mean_error = float(np.mean(errors))
            self.std_error = float(np.std(errors))
            
            # Ensure std is not zero
            if self.std_error < 1e-6:
                self.std_error = 1.0
    
    def detect(self, test_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies in test data.
        
        Args:
            test_data: Test samples, shape (n_samples, n_channels, hist_bins)
            
        Returns:
            anomaly_scores: Normalized anomaly scores [0, 1] for each sample
            raw_errors: Raw MSE reconstruction errors
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before detection")
        
        self.model.eval()
        with torch.no_grad():
            flat_data = torch.FloatTensor(self._flatten_batch(test_data)).to(self.device)
            reconstructions, _ = self.model(flat_data)
            
            # Compute per-sample MSE reconstruction error
            raw_errors = torch.mean((reconstructions - flat_data) ** 2, dim=1)
            raw_errors = raw_errors.cpu().numpy()
        
        # Normalize errors to [0, 1] using training statistics
        # (clipped sigmoid normalization)
        normalized_scores = np.clip(
            (raw_errors - self.mean_error) / (3 * self.std_error + 1e-8),
            0, 1
        )
        
        return normalized_scores, raw_errors
    
    def get_latent_representation(self, data: np.ndarray) -> np.ndarray:
        """
        Get latent representations for visualization or further analysis.
        
        Args:
            data: Input data, shape (n_samples, n_channels, hist_bins)
            
        Returns:
            Latent vectors, shape (n_samples, latent_dim)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting latent representations")
        
        self.model.eval()
        with torch.no_grad():
            flat_data = torch.FloatTensor(self._flatten_batch(data)).to(self.device)
            latent = self.model.encode(flat_data)
            latent = latent.cpu().numpy()
        
        return latent
