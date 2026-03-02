"""
ML4DQM Agent: Agentic Decision-Making for Data Quality Monitoring
Follows the HEPTAPOD framework for intelligent agent behavior
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import logging
import os
from src.anomaly_detector import AnomalyDetector
from src.drift_detector import DriftDetector
from config import AGENT_CONFIG, AUTOENCODER_CONFIG

# Configure logging
def _setup_logging():
    """Set up structured logging for the DQM agent"""
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, "dqm_agent.log")
    
    logger = logging.getLogger("DQMAgent")
    logger.setLevel(logging.DEBUG)
    
    # File handler with detailed format
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    
    # Only add handler if not already added (avoid duplicates)
    if not logger.handlers:
        logger.addHandler(file_handler)
    
    return logger

# Initialize logger at module level
logger = _setup_logging()


@dataclass
class DQMDecision:
    """Structured output from the DQM agent"""
    status: str  # "GOOD_DATA", "BAD_DATA", or "UNCERTAIN"
    anomaly_score: float  # Anomaly severity [0, 1]
    drift_score: float  # Distribution drift severity [0, 1]
    combined_score: float  # Combined decision score
    explanation: str  # Human-readable explanation
    recommendation: str  # Action recommendation
    affected_channels: List[int]  # Which detector channels are affected
    confidence: float  # Confidence in decision [0, 1]


class DQMAgent:
    """
    Intelligent agent for Data Quality Monitoring in High Energy Physics.
    
    HEPTAPOD-inspired workflow:
    1. OBSERVE: Ingest detector histogram data
    2. ANALYZE: Compute anomaly scores and detect distribution drift
    3. DECIDE: Make data quality decision based on analysis
    4. EXPLAIN: Provide human-readable explanation and root cause
    5. RECOMMEND: Suggest action (accept/investigate/reject data)
    
    This agent learns from clean reference data and can autonomously
    detect anomalies, distribution shifts, and produce actionable recommendations.
    """
    
    def __init__(self, device: str = "cpu"):
        """
        Initialize the DQM agent.
        
        Args:
            device: "cpu" or "cuda" for model computation
        """
        self.device = device
        self.anomaly_detector = AnomalyDetector(device=device)
        self.drift_detector = DriftDetector()
        self.is_trained = False
        
        logger.info(f"DQM Agent initialized on device: {device}")
        
    def train(
        self,
        reference_data: np.ndarray,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """
        Train agent on clean reference data.
        
        This is the learning phase where the agent:
        - Trains autoencoder on normal data patterns
        - Establishes baseline distributions for drift detection
        
        Args:
            reference_data: Clean training data (n_samples, n_channels, hist_bins)
            verbose: Print training progress
            
        Returns:
            Training metrics
        """
        logger.info(f"Starting DQM Agent training with {reference_data.shape[0]} reference samples")
        
        print("\n" + "="*60)
        print("TRAINING DQM AGENT")
        print("="*60)
        
        # Phase 1: Train anomaly detector
        print("\n[1/2] Training autoencoder on reference data...")
        logger.info("Training autoencoder on reference data")
        losses = self.anomaly_detector.train(reference_data, verbose=verbose)
        logger.info(f"Autoencoder training complete. Final loss: {losses[-1]:.6f}")
        
        # Phase 2: Set reference distribution for drift detection
        print("[2/2] Establishing reference distribution for drift detection...")
        logger.info("Establishing reference distribution for drift detection")
        self.drift_detector.set_reference(reference_data)
        logger.info("Reference distribution set")
        
        self.is_trained = True
        
        metrics = {
            "final_reconstruction_loss": losses[-1],
            "mean_reconstruction_error": self.anomaly_detector.mean_error,
            "reference_samples": reference_data.shape[0],
        }
        
        print(f"\nTraining Complete!")
        print(f"  Final reconstruction loss: {metrics['final_reconstruction_loss']:.6f}")
        print(f"  Mean error on reference: {metrics['mean_reconstruction_error']:.6f}")
        print(f"  Reference samples: {metrics['reference_samples']}")
        
        logger.info(f"DQM Agent training complete. Metrics: {metrics}")
        
        return metrics
    
    def _identify_anomalous_channels(
        self,
        data: np.ndarray,
        anomaly_scores: np.ndarray,
    ) -> List[int]:
        """
        Identify which detector channels are problematic.
        
        Simple heuristic: channels with high variance or extreme values
        """
        n_channels = data.shape[1]
        affected = []
        
        for ch in range(n_channels):
            channel_data = data[:, ch, :]
            
            # Flag if channel has very low signal
            mean_signal = np.mean(channel_data)
            if mean_signal < 0.01:  # Essentially dead
                affected.append(ch)
            
            # Flag if channel has extreme values
            max_signal = np.max(channel_data)
            if max_signal > 10.0:  # Noise spike
                affected.append(ch)
        
        return list(set(affected))
    
    def _generate_explanation(
        self,
        anomaly_score: float,
        drift_score: float,
        affected_channels: List[int],
    ) -> str:
        """Generate human-readable explanation of decision"""
        explanation_parts = []
        
        # Anomaly component
        if anomaly_score > 0.7:
            explanation_parts.append(
                f"Autoencoder detected significant reconstruction error ({anomaly_score:.2f}), "
                "indicating anomalous detector behavior"
            )
        elif anomaly_score > 0.3:
            explanation_parts.append(
                f"Moderate anomaly score ({anomaly_score:.2f}) suggests subtle issues"
            )
        
        # Drift component
        if drift_score > 0.7:
            explanation_parts.append(
                f"Distribution significantly shifted from reference ({drift_score:.2f}), "
                "possible detector calibration drift"
            )
        elif drift_score > 0.3:
            explanation_parts.append(
                f"Mild distribution shift detected ({drift_score:.2f})"
            )
        
        # Channel information
        if affected_channels:
            channel_str = ", ".join(map(str, affected_channels[:3]))
            if len(affected_channels) > 3:
                channel_str += f", ... ({len(affected_channels)} total)"
            explanation_parts.append(f"Affected channels: {channel_str}")
        
        if not explanation_parts:
            explanation_parts.append("Data appears nominal with no significant anomalies detected")
        
        return "; ".join(explanation_parts)
    
    def _generate_recommendation(
        self,
        status: str,
        anomaly_score: float,
        drift_score: float,
    ) -> str:
        """Generate actionable recommendation"""
        if status == "GOOD_DATA":
            return "✓ Accept data. Proceed with physics analysis."
        
        elif status == "UNCERTAIN":
            rec_parts = []
            if anomaly_score > 0.4:
                rec_parts.append("Review anomaly detector latent representation")
            if drift_score > 0.4:
                rec_parts.append("Check detector calibration log")
            if not rec_parts:
                rec_parts.append("Perform manual QA review")
            return f"⚠ Uncertain quality. {'; '.join(rec_parts).capitalize()}"
        
        else:  # BAD_DATA
            rec_parts = []
            if anomaly_score > drift_score:
                rec_parts.append("Investigate detector hardware malfunction")
            else:
                rec_parts.append("Recalibrate detector")
            rec_parts.append("Do not use in physics analysis")
            return f"✗ Reject data. {'; '.join(rec_parts).capitalize()}"
    
    def analyze(self, test_data: np.ndarray) -> List[DQMDecision]:
        """
        Analyze detector data and make data quality decisions.
        
        This is the inference phase where the agent:
        1. OBSERVES the incoming data
        2. ANALYZES for anomalies and distribution drift
        3. DECIDES on data quality status
        4. EXPLAINS findings and recommends actions
        
        Args:
            test_data: Data to analyze (n_samples, n_channels, hist_bins)
            
        Returns:
            List of DQMDecision objects, one per sample
        """
        if not self.is_trained:
            raise ValueError("Agent must be trained before analysis")
        
        n_samples = test_data.shape[0]
        decisions = []
        
        logger.info(f"Starting analysis of {n_samples} detector samples")
        
        # OBSERVE: Ingest data
        print("\n" + "="*60)
        print(f"ANALYZING {n_samples} DETECTOR SAMPLES")
        print("="*60)
        
        # ANALYZE: Compute anomaly scores
        print("\n[1/3] Computing anomaly scores...")
        logger.info("Computing anomaly scores via autoencoder")
        anomaly_scores, raw_errors = self.anomaly_detector.detect(test_data)
        print(f"  Mean anomaly score: {np.mean(anomaly_scores):.4f}")
        print(f"  Max anomaly score: {np.max(anomaly_scores):.4f}")
        logger.info(f"Anomaly detection complete. Mean score: {np.mean(anomaly_scores):.4f}, Max: {np.max(anomaly_scores):.4f}")
        
        # ANALYZE: Detect distribution drift
        print("[2/3] Detecting distribution drift...")
        logger.info("Detecting distribution drift via KL divergence")
        drift_score, has_drift = self.drift_detector.detect_drift(test_data)
        print(f"  Overall drift score: {drift_score:.4f}")
        print(f"  Has drift: {has_drift}")
        logger.info(f"Drift detection complete. Drift score: {drift_score:.4f}, Has drift: {has_drift}")
        
        # DECIDE: Make quality decisions for each sample
        print("[3/3] Making data quality decisions...")
        
        for i in range(n_samples):
            sample = test_data[i:i+1]  # Keep dimensions
            
            # Anomaly component (normalized)
            anom_score = float(anomaly_scores[i])
            
            # Drift component (scaled down for per-sample)
            drift_component = drift_score * 0.3  # Drift is batch-level, reduce influence
            
            # Combined score: weighted average
            combined_score = (
                AGENT_CONFIG["anomaly_weight"] * anom_score +
                AGENT_CONFIG["drift_weight"] * drift_component
            )
            combined_score = min(combined_score, 1.0)
            
            # DECIDE: Classify data quality
            if combined_score < AGENT_CONFIG["good_data_threshold"]:
                status = "GOOD_DATA"
                confidence = 1.0 - (combined_score / AGENT_CONFIG["good_data_threshold"])
            elif combined_score < AGENT_CONFIG["uncertain_threshold"]:
                status = "UNCERTAIN"
                confidence = 0.5
            else:
                status = "BAD_DATA"
                confidence = (combined_score - AGENT_CONFIG["uncertain_threshold"]) / (1.0 - AGENT_CONFIG["uncertain_threshold"])
            
            # Identify affected channels
            affected_channels = self._identify_anomalous_channels(sample, np.array([anom_score]))
            
            # EXPLAIN: Generate explanations
            explanation = self._generate_explanation(anom_score, drift_component, affected_channels)
            recommendation = self._generate_recommendation(status, anom_score, drift_component)
            
            # Log individual decision
            logger.info(
                f"Sample {i}: Status={status}, Anomaly={anom_score:.4f}, Drift={drift_component:.4f}, "
                f"Combined={combined_score:.4f}, Confidence={confidence:.2%}, Affected_channels={affected_channels}"
            )
            
            # Create decision
            decision = DQMDecision(
                status=status,
                anomaly_score=anom_score,
                drift_score=drift_component,
                combined_score=combined_score,
                explanation=explanation,
                recommendation=recommendation,
                affected_channels=affected_channels,
                confidence=confidence,
            )
            decisions.append(decision)
        
        # Summary statistics
        print("\n" + "-"*60)
        print("ANALYSIS SUMMARY")
        print("-"*60)
        good_count = sum(1 for d in decisions if d.status == "GOOD_DATA")
        bad_count = sum(1 for d in decisions if d.status == "BAD_DATA")
        uncertain_count = sum(1 for d in decisions if d.status == "UNCERTAIN")
        
        print(f"Good Data:     {good_count:3d} ({100*good_count/n_samples:.1f}%)")
        print(f"Bad Data:      {bad_count:3d} ({100*bad_count/n_samples:.1f}%)")
        print(f"Uncertain:     {uncertain_count:3d} ({100*uncertain_count/n_samples:.1f}%)")
        
        logger.info(
            f"Analysis complete. Results: Good={good_count} ({100*good_count/n_samples:.1f}%), "
            f"Bad={bad_count} ({100*bad_count/n_samples:.1f}%), "
            f"Uncertain={uncertain_count} ({100*uncertain_count/n_samples:.1f}%)"
        )
        
        return decisions
    
    def report(self, decisions: List[DQMDecision], detailed: bool = False):
        """
        Pretty-print analysis results.
        
        Args:
            decisions: List of DQMDecision objects from analyze()
            detailed: If True, print detailed info for each sample
        """
        print("\n" + "="*60)
        print("DQM AGENT DETAILED REPORT")
        print("="*60)
        
        for idx, decision in enumerate(decisions):
            if not detailed and idx > 5:  # Show first 5 in summary mode
                print(f"\n... ({len(decisions) - 5} more samples not shown)")
                break
            
            print(f"\n[Sample {idx}] Status: {decision.status}")
            print(f"  Anomaly Score:  {decision.anomaly_score:.4f}")
            print(f"  Drift Score:    {decision.drift_score:.4f}")
            print(f"  Combined Score: {decision.combined_score:.4f}")
            print(f"  Confidence:     {decision.confidence:.2%}")
            print(f"  Explanation:    {decision.explanation}")
            print(f"  Recommendation: {decision.recommendation}")
            if decision.affected_channels:
                print(f"  Affected Ch:    {decision.affected_channels}")
