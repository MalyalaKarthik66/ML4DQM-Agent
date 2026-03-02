"""
Configuration for ML4DQM Agent
"""

# Data simulation config
DATA_CONFIG = {
    "n_channels": 8,  # Number of detector channels (e.g., detector subsystems)
    "hist_bins": 64,  # Number of histogram bins per channel
    "n_samples": 1000,  # Samples per batch for training
    "n_test_samples": 200,  # Test samples
}

# Autoencoder config
AUTOENCODER_CONFIG = {
    "input_dim": 512,  # n_channels * hist_bins = 8 * 64
    "hidden_dim": 256,
    "latent_dim": 8,
    "learning_rate": 1e-3,
    "epochs": 20,
    "batch_size": 32,
    "anomaly_threshold": 0.35,  # Reconstruction error threshold
}

# Drift detection config
DRIFT_CONFIG = {
    "reference_window": 100,  # Samples to use as reference distribution
    "test_window": 50,  # Samples to test for drift
    "kl_threshold": 0.15,  # KL divergence threshold for drift
}

# Agent config
AGENT_CONFIG = {
    "anomaly_weight": 0.6,  # Weight for anomaly score in decision
    "drift_weight": 0.4,  # Weight for drift score in decision
    "good_data_threshold": 0.3,  # Combined score below this = GOOD
    "uncertain_threshold": 0.6,  # Between thresholds = UNCERTAIN
}

# Simulation anomaly config
ANOMALY_PATTERNS = {
    "dead_channel": {
        "probability": 0.05,  # 5% chance per sample
        "description": "Detector channel produces zero signal",
    },
    "noise_spike": {
        "probability": 0.1,  # 10% chance per sample
        "description": "Sudden high-frequency noise in data",
    },
    "distribution_shift": {
        "probability": 0.08,  # 8% chance per sample
        "description": "Shift in underlying physics distribution",
    },
}
