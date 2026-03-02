"""
Simple Example: Using the DQM Agent
Demonstrates the basic workflow for training and analyzing data
"""

import numpy as np
from src.dqm_agent import DQMAgent
from src.data_simulator import DetectorDataSimulator


def example_basic_usage():
    """Example 1: Basic train and analyze"""
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Train and Analyze")
    print("="*70)
    
    # Step 1: Generate data
    simulator = DetectorDataSimulator(seed=42)
    
    print("\nGenerating data...")
    # Clean data for training
    clean_data, _ = simulator.generate_batch(n_samples=500, anomaly_rate=0.0)
    # Test data with some anomalies
    test_data, test_meta = simulator.generate_batch(n_samples=50, anomaly_rate=0.3)
    print(f"  Training: {clean_data.shape}")
    print(f"  Test: {test_data.shape}")
    
    # Step 2: Create and train agent
    print("\nTraining agent...")
    agent = DQMAgent(device="cpu")
    agent.train(clean_data)
    
    # Step 3: Analyze test data
    print("\nAnalyzing test data...")
    decisions = agent.analyze(test_data)
    
    # Step 4: Check results
    print("\nResults (first 5 samples):")
    for i, decision in enumerate(decisions[:5]):
        print(f"\n  Sample {i}: {decision.status}")
        print(f"    Anomaly score: {decision.anomaly_score:.4f}")
        print(f"    Drift score: {decision.drift_score:.4f}")
        print(f"    Explanation: {decision.explanation[:80]}...")


def example_latent_space():
    """Example 2: Get latent representations for visualization"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Latent Space Representations")
    print("="*70)
    
    # Generate data
    simulator = DetectorDataSimulator(seed=42)
    clean_data, _ = simulator.generate_batch(n_samples=500, anomaly_rate=0.0)
    test_data, _ = simulator.generate_batch(n_samples=100, anomaly_rate=0.5)
    
    # Train agent
    agent = DQMAgent(device="cpu")
    print("\nTraining agent...")
    agent.train(clean_data)
    
    # Get latent representations
    print("Getting latent representations...")
    clean_latent = agent.anomaly_detector.get_latent_representation(clean_data[:20])
    test_latent = agent.anomaly_detector.get_latent_representation(test_data)
    
    print(f"\n  Clean data latent shape: {clean_latent.shape}")
    print(f"  Test data latent shape: {test_latent.shape}")
    print(f"\n  Clean data latent mean: {np.mean(clean_latent, axis=0)[:4]}")
    print(f"  Test data latent mean: {np.mean(test_latent, axis=0)[:4]}")
    print("\n  (These 8D vectors can be visualized with t-SNE or UMAP)")


def example_per_channel_drift():
    """Example 3: Per-channel drift detection"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Per-Channel Drift Detection")
    print("="*70)
    
    # Generate data
    simulator = DetectorDataSimulator(seed=42)
    clean_data, _ = simulator.generate_batch(n_samples=500, anomaly_rate=0.0)
    test_data_with_shift, _ = simulator.generate_batch(n_samples=50, anomaly_rate=0.6)
    
    # Train agent
    agent = DQMAgent(device="cpu")
    print("\nTraining agent...")
    agent.train(clean_data)
    
    # Detect per-channel drift
    print("\nDetecting drift per channel...")
    channel_scores, channel_has_drift = agent.drift_detector.detect_drift_per_channel(
        test_data_with_shift
    )
    
    print(f"\nChannel-wise drift scores:")
    for ch in range(len(channel_scores)):
        status = "DRIFTED" if channel_has_drift[ch] else "STABLE"
        print(f"  Channel {ch}: {channel_scores[ch]:.4f} [{status}]")


def example_threshold_tuning():
    """Example 4: Understanding decision thresholds"""
    print("\n" + "="*70)
    print("EXAMPLE 4: Understanding Decision Thresholds")
    print("="*70)
    
    from config import AGENT_CONFIG
    
    print("\nCurrent thresholds:")
    print(f"  Good data threshold:    {AGENT_CONFIG['good_data_threshold']}")
    print(f"  Uncertain threshold:    {AGENT_CONFIG['uncertain_threshold']}")
    print(f"  Anomaly weight:         {AGENT_CONFIG['anomaly_weight']}")
    print(f"  Drift weight:           {AGENT_CONFIG['drift_weight']}")
    
    print("\nDecision logic:")
    print("  if combined_score < 0.3:")
    print("    status = GOOD_DATA")
    print("  elif combined_score < 0.6:")
    print("    status = UNCERTAIN")
    print("  else:")
    print("    status = BAD_DATA")
    
    print("\nTuning: Modify AGENT_CONFIG in config.py to adjust")


def example_batch_analysis():
    """Example 5: Batch analysis with statistics"""
    print("\n" + "="*70)
    print("EXAMPLE 5: Batch Analysis and Statistics")
    print("="*70)
    
    # Generate data
    simulator = DetectorDataSimulator(seed=42)
    clean_data, _ = simulator.generate_batch(n_samples=500, anomaly_rate=0.0)
    test_data, test_meta = simulator.generate_batch(n_samples=100, anomaly_rate=0.4)
    
    # Train and analyze
    agent = DQMAgent(device="cpu")
    print("\nTraining...")
    agent.train(clean_data)
    
    print("Analyzing batch of 100 samples...")
    decisions = agent.analyze(test_data)
    
    # Statistics
    good_count = sum(1 for d in decisions if d.status == "GOOD_DATA")
    bad_count = sum(1 for d in decisions if d.status == "BAD_DATA")
    uncertain_count = sum(1 for d in decisions if d.status == "UNCERTAIN")
    
    avg_anomaly = np.mean([d.anomaly_score for d in decisions])
    avg_drift = np.mean([d.drift_score for d in decisions])
    avg_confidence = np.mean([d.confidence for d in decisions])
    
    print(f"\nBatch Statistics:")
    print(f"  Good Data:     {good_count:3d} ({100*good_count/100:.1f}%)")
    print(f"  Bad Data:      {bad_count:3d} ({100*bad_count/100:.1f}%)")
    print(f"  Uncertain:     {uncertain_count:3d} ({100*uncertain_count/100:.1f}%)")
    print(f"\nScores (mean):")
    print(f"  Anomaly:       {avg_anomaly:.4f}")
    print(f"  Drift:         {avg_drift:.4f}")
    print(f"  Confidence:    {avg_confidence:.2%}")


if __name__ == "__main__":
    # Run all examples
    example_basic_usage()
    example_latent_space()
    example_per_channel_drift()
    example_threshold_tuning()
    example_batch_analysis()
    
    print("\n" + "="*70)
    print("✓ All examples completed!")
    print("="*70 + "\n")
