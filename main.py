"""
ML4DQM Main Runner
Entry point for the Data Quality Monitoring Agent
"""

import numpy as np
from src.data_simulator import DetectorDataSimulator
from src.dqm_agent import DQMAgent
from config import DATA_CONFIG


def main():
    """
    Main execution flow:
    1. Generate synthetic detector data (clean + anomalous)
    2. Train DQM agent on clean data
    3. Test agent on new data (mix of good and bad)
    4. Display results and recommendations
    """
    
    print("\n" + "="*70)
    print(" " * 15 + "ML4DQM: ML for Data Quality Monitoring")
    print(" " * 10 + "High Energy Physics Detector Monitoring Agent")
    print("="*70)
    
    # ==================== STEP 1: DATA GENERATION ====================
    print("\n[STEP 1] Generating Synthetic Detector Data")
    print("-" * 70)
    
    simulator = DetectorDataSimulator(seed=42)
    
    # Generate clean training data
    print(f"  Generating {DATA_CONFIG['n_samples']} clean training samples...")
    train_data, train_meta = simulator.generate_batch(
        n_samples=DATA_CONFIG["n_samples"],
        anomaly_rate=0.0,  # All clean
    )
    print(f"  ✓ Training data shape: {train_data.shape}")
    
    # Generate test data with realistic anomaly rate
    print(f"  Generating {DATA_CONFIG['n_test_samples']} test samples (20% anomalous)...")
    test_data, test_meta = simulator.generate_batch(
        n_samples=DATA_CONFIG["n_test_samples"],
        anomaly_rate=0.2,  # 20% contain anomalies
    )
    print(f"  ✓ Test data shape: {test_data.shape}")
    
    # Count anomalies in test set
    test_anomaly_count = sum(1 for m in test_meta if m["is_anomalous"])
    print(f"  ✓ Test set contains {test_anomaly_count} anomalous samples")
    
    # ==================== STEP 2: AGENT TRAINING ====================
    print("\n[STEP 2] Training DQM Agent")
    print("-" * 70)
    
    agent = DQMAgent(device="cpu")  # Use CPU for cross-platform compatibility
    
    training_metrics = agent.train(
        reference_data=train_data,
        verbose=True,
    )
    
    # ==================== STEP 3: AGENT INFERENCE ====================
    print("\n[STEP 3] Running Agent Analysis on Test Data")
    print("-" * 70)
    
    decisions = agent.analyze(test_data)
    
    # ==================== STEP 4: RESULTS & EVALUATION ====================
    print("\n[STEP 4] Results and Evaluation")
    print("-" * 70)
    
    # Print detailed report for first few samples
    print("\nDetailed decisions for first 10 samples:")
    agent.report(decisions[:10], detailed=False)
    
    # Evaluate against ground truth
    print("\n" + "="*70)
    print("EVALUATION AGAINST GROUND TRUTH")
    print("="*70)
    
    tp = 0  # True positives (correctly identified anomalies)
    tn = 0  # True negatives (correctly identified good data)
    fp = 0  # False positives (incorrectly flagged as bad)
    fn = 0  # False negatives (missed anomalies)
    
    for i, (decision, meta) in enumerate(zip(decisions, test_meta)):
        is_truly_anomalous = meta["is_anomalous"]
        is_flagged_bad = decision.status in ["BAD_DATA", "UNCERTAIN"]
        
        if is_truly_anomalous and is_flagged_bad:
            tp += 1
        elif not is_truly_anomalous and not is_flagged_bad:
            tn += 1
        elif not is_truly_anomalous and is_flagged_bad:
            fp += 1
        else:
            fn += 1
    
    # Compute metrics
    accuracy = (tp + tn) / len(decisions) if len(decisions) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\nConfusion Matrix:")
    print(f"  True Positives (Anomalies correctly caught):   {tp}")
    print(f"  True Negatives (Good data correctly passed):   {tn}")
    print(f"  False Positives (Good data wrongly flagged):   {fp}")
    print(f"  False Negatives (Anomalies missed):            {fn}")
    
    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:  {accuracy:.1%}")
    print(f"  Precision: {precision:.1%} (of flagged, how many are actually bad)")
    print(f"  Recall:    {recall:.1%} (of true anomalies, how many caught)")
    print(f"  F1 Score:  {f1:.4f}")
    
    # ==================== STEP 5: EXAMPLE USAGE ====================
    print("\n" + "="*70)
    print("EXAMPLE: ANALYZING A NEW SAMPLE")
    print("="*70)
    
    # Generate a new sample with anomaly
    new_sample, new_meta = simulator.generate_batch(n_samples=1, anomaly_rate=1.0)
    new_decisions = agent.analyze(new_sample)
    
    decision = new_decisions[0]
    print(f"\nStatus: {decision.status}")
    print(f"Anomaly Score: {decision.anomaly_score:.4f}")
    print(f"Drift Score: {decision.drift_score:.4f}")
    print(f"Explanation: {decision.explanation}")
    print(f"Recommendation: {decision.recommendation}")
    
    # ==================== FINISH ====================
    print("\n" + "="*70)
    print("✓ ML4DQM Agent Analysis Complete!")
    print("="*70 + "\n")
    
    return {
        "training_metrics": training_metrics,
        "test_decisions": decisions,
        "evaluation": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    }


if __name__ == "__main__":
    results = main()
