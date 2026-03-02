"""
Synthetic Detector Data Simulator
Generates realistic detector histogram data with optional anomalies
"""

import numpy as np
from typing import Tuple, Dict, List
from config import DATA_CONFIG, ANOMALY_PATTERNS


class DetectorDataSimulator:
    """
    Simulates detector histogram data from high energy physics experiments.
    
    In a real HEP detector:
    - Channels represent different detector subsystems
    - Each histogram shows energy/momentum distributions from physics events
    - We simulate histograms with realistic shapes and optional anomalies
    """
    
    def __init__(self, seed: int = 42):
        """Initialize simulator with random seed for reproducibility"""
        self.seed = seed
        np.random.seed(seed)
        self.n_channels = DATA_CONFIG["n_channels"]
        self.hist_bins = DATA_CONFIG["hist_bins"]
        
    def _generate_physics_distribution(self, center_shift: float = 0.0) -> np.ndarray:
        """
        Generate a realistic physics histogram shape.
        Mimics typical HEP distributions (e.g., exponential decay, gaussian peaks)
        
        Args:
            center_shift: Shifts the peak location (for drift simulation)
            
        Returns:
            Histogram with realistic physics shape
        """
        # Create bin centers
        bins = np.linspace(-5, 5, self.hist_bins)
        
        # Combine multiple distributions for realistic shape
        # 1. Main peak from signal (gaussian-like)
        signal = np.exp(-((bins - center_shift) ** 2) / 0.5)
        
        # 2. Background with exponential tail
        background = np.exp(-np.abs(bins) / 2)
        
        # 3. Add some structure via polynomial modulation
        modulation = 1 + 0.2 * np.sin(3 * bins)
        
        histogram = (signal + 0.3 * background) * modulation
        
        # Add small random noise
        histogram += np.random.normal(0, 0.01, self.hist_bins)
        
        # Ensure non-negative and normalize
        histogram = np.maximum(histogram, 0)
        histogram = histogram / (histogram.sum() + 1e-8)
        
        return histogram
    
    def _apply_dead_channel(self, histogram: np.ndarray, channel_idx: int) -> np.ndarray:
        """Simulate a completely dead detector channel (all zeros)"""
        histogram[:] = 1e-6  # Nearly zero but not exactly (for numerical stability)
        return histogram
    
    def _apply_noise_spike(self, histogram: np.ndarray) -> np.ndarray:
        """Simulate sudden noise spike in the histogram"""
        # Add high-amplitude spike at random location
        spike_idx = np.random.randint(0, self.hist_bins)
        spike_width = np.random.randint(1, 5)
        histogram[spike_idx:spike_idx+spike_width] += np.random.uniform(0.5, 2.0)
        return histogram
    
    def _apply_distribution_shift(self, histogram: np.ndarray) -> np.ndarray:
        """Simulate shift in the underlying physics distribution"""
        # Regenerate with center shift
        shifted = self._generate_physics_distribution(center_shift=np.random.uniform(-1.5, 1.5))
        # Blend original with shifted
        histogram = 0.5 * histogram + 0.5 * shifted
        return histogram
    
    def generate_sample(self, inject_anomaly: bool = False) -> Tuple[np.ndarray, Dict]:
        """
        Generate a single detector data sample (8 channels x 64 bins)
        
        Args:
            inject_anomaly: If True, randomly inject one anomaly pattern
            
        Returns:
            Sample array of shape (n_channels, hist_bins) and metadata dict
        """
        # Create baseline clean histograms for all channels
        sample = np.zeros((self.n_channels, self.hist_bins))
        metadata = {
            "anomalies": [],
            "is_anomalous": False,
        }
        
        for ch in range(self.n_channels):
            sample[ch] = self._generate_physics_distribution()
        
        # Optionally inject anomalies
        if inject_anomaly:
            anomaly_type = np.random.choice(list(ANOMALY_PATTERNS.keys()))
            
            if anomaly_type == "dead_channel":
                affected_channel = np.random.randint(0, self.n_channels)
                sample[affected_channel] = self._apply_dead_channel(
                    sample[affected_channel], affected_channel
                )
                metadata["anomalies"].append(f"Dead channel {affected_channel}")
                
            elif anomaly_type == "noise_spike":
                affected_channel = np.random.randint(0, self.n_channels)
                sample[affected_channel] = self._apply_noise_spike(sample[affected_channel])
                metadata["anomalies"].append(f"Noise spike in channel {affected_channel}")
                
            elif anomaly_type == "distribution_shift":
                affected_channel = np.random.randint(0, self.n_channels)
                sample[affected_channel] = self._apply_distribution_shift(sample[affected_channel])
                metadata["anomalies"].append(f"Distribution shift in channel {affected_channel}")
            
            metadata["is_anomalous"] = True
        
        return sample, metadata
    
    def generate_batch(
        self, n_samples: int, anomaly_rate: float = 0.0
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        Generate a batch of samples with specified anomaly rate.
        
        Args:
            n_samples: Number of samples to generate
            anomaly_rate: Fraction of samples that should have anomalies [0, 1]
            
        Returns:
            Batch array of shape (n_samples, n_channels, hist_bins)
            List of metadata dicts for each sample
        """
        batch = []
        metadata_list = []
        n_anomalies = int(n_samples * anomaly_rate)
        
        # Generate clean samples
        for i in range(n_samples - n_anomalies):
            sample, meta = self.generate_sample(inject_anomaly=False)
            batch.append(sample)
            metadata_list.append(meta)
        
        # Generate anomalous samples
        for i in range(n_anomalies):
            sample, meta = self.generate_sample(inject_anomaly=True)
            batch.append(sample)
            metadata_list.append(meta)
        
        # Shuffle
        indices = np.random.permutation(n_samples)
        batch = np.array(batch)[indices]
        metadata_list = [metadata_list[i] for i in indices]
        
        return batch, metadata_list
