"""
Distribution Drift Detection
Detects shifts in the underlying physics distributions using KL divergence
"""

import numpy as np
from scipy.spatial.distance import jensenshannon
from typing import Tuple, Optional
from config import DRIFT_CONFIG


class DriftDetector:
    """
    Detects distribution drift in detector data.
    
    Approach:
    - Maintains a reference distribution from known-good data
    - Compares incoming data distributions to reference
    - Uses KL divergence (information-theoretic distance) to measure shift
    
    In HEP context: Detects when underlying physics distributions change
    (e.g., due to detector calibration drift, changing beam properties)
    """
    
    def __init__(self):
        """Initialize drift detector"""
        self.reference_distribution = None
        self.reference_data_collected = 0
        
    def _compute_distribution(self, data: np.ndarray) -> np.ndarray:
        """
        Compute probability distribution from histogram data.
        
        Args:
            data: Shape (n_samples, n_channels, hist_bins)
            
        Returns:
            Aggregated normalized distribution across all samples and channels
        """
        # Flatten across samples and channels, aggregate across bins
        flattened = data.reshape(-1, data.shape[-1])  # (n_samples * n_channels, hist_bins)
        
        # Sum across all samples and channels to get aggregate histogram
        aggregate = np.sum(flattened, axis=0)
        
        # Normalize to probability distribution
        aggregate = aggregate / (np.sum(aggregate) + 1e-10)
        
        return aggregate
    
    def set_reference(self, reference_data: np.ndarray):
        """
        Set reference distribution from known-good data.
        
        Args:
            reference_data: Clean training data, shape (n_samples, n_channels, hist_bins)
        """
        self.reference_distribution = self._compute_distribution(reference_data)
        self.reference_data_collected = reference_data.shape[0]
    
    def _kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """
        Compute KL divergence D_KL(P || Q) = sum(P * log(P/Q))
        Using Jensen-Shannon divergence for numerical stability (symmetric version)
        
        Args:
            p: First probability distribution
            q: Second probability distribution
            
        Returns:
            Divergence value (non-negative, 0 if distributions identical)
        """
        # Small epsilon to avoid log(0)
        eps = 1e-10
        p = np.clip(p, eps, 1.0)
        q = np.clip(q, eps, 1.0)
        
        # Jensen-Shannon divergence (symmetric and bounded)
        js_div = jensenshannon(p, q)
        
        return float(js_div)
    
    def detect_drift(self, test_data: np.ndarray) -> Tuple[float, bool]:
        """
        Detect distribution drift in test data compared to reference.
        
        Args:
            test_data: Test samples, shape (n_samples, n_channels, hist_bins)
            
        Returns:
            drift_score: Normalized drift score [0, 1]
            has_drift: Boolean indicating if drift is detected
        """
        if self.reference_distribution is None:
            raise ValueError("Reference distribution must be set first (call set_reference)")
        
        # Compute test distribution
        test_distribution = self._compute_distribution(test_data)
        
        # Compute KL divergence
        kl_div = self._kl_divergence(self.reference_distribution, test_distribution)
        
        # Normalize KL divergence to [0, 1] using sigmoid-like function
        # With threshold, kl_div of 0 -> score 0, kl_div of threshold -> score ~0.5
        threshold = DRIFT_CONFIG["kl_threshold"]
        drift_score = 1.0 / (1.0 + np.exp(-10 * (kl_div - threshold)))
        
        # Detect drift if KL divergence exceeds threshold
        has_drift = kl_div > threshold
        
        return float(drift_score), has_drift
    
    def detect_drift_per_channel(self, test_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect drift per detector channel.
        Useful for identifying which subsystem has drifted.
        
        Args:
            test_data: Test samples, shape (n_samples, n_channels, hist_bins)
            
        Returns:
            channel_drift_scores: Drift score per channel, shape (n_channels,)
            channel_has_drift: Boolean per channel
        """
        if self.reference_distribution is None:
            raise ValueError("Reference distribution must be set first (call set_reference)")
        
        n_channels = test_data.shape[1]
        channel_drift_scores = np.zeros(n_channels)
        channel_has_drift = np.zeros(n_channels, dtype=bool)
        
        # Compute reference per channel
        ref_per_channel = np.mean(self.reference_distribution.reshape(1, -1), axis=0)
        
        for ch in range(n_channels):
            # Get this channel's data across all samples
            test_ch_data = test_data[:, ch, :]
            test_ch_dist = np.sum(test_ch_data, axis=0)
            test_ch_dist = test_ch_dist / (np.sum(test_ch_dist) + 1e-10)
            
            # Reference for this channel
            ref_ch_data = self.reference_data_collected  # Approximate
            
            # Compute KL divergence per channel
            kl_ch = self._kl_divergence(ref_per_channel, test_ch_dist)
            
            threshold = DRIFT_CONFIG["kl_threshold"]
            channel_drift_scores[ch] = 1.0 / (1.0 + np.exp(-10 * (kl_ch - threshold)))
            channel_has_drift[ch] = kl_ch > threshold
        
        return channel_drift_scores, channel_has_drift
