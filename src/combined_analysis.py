"""
Combined Dyslexia Analysis
==========================

This module integrates eye movement analysis with handwriting analysis
to provide comprehensive dyslexia assessment. It combines multiple
modalities for improved accuracy and provides unified scoring.

Integration features:
- Multi-modal feature fusion
- Weighted ensemble scoring
- Confidence assessment
- Comprehensive reporting

Author: ML Team
Date: 2026
"""

import numpy as np
import pandas as pd
import logging
import os
import json
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

from .config import LOGS_DIR, MODEL_DIR
from .eye_tracking import EyeTracker
from .visual_tasks import VisualTaskManager, TaskType
from .gaze_analysis import GazeAnalyzer
from .eye_ml_model import EyeMovementClassifier, EyeMovementEnsemble
from .eye_interface import EyeTrackingInterface, EyeAnalysisDashboard

# Setup logging
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, 'combined_analysis.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class CombinedDyslexiaAnalyzer:
    def __init__(self):
        """Initialize analyzer."""
        pass

    def run_complete_assessment(self, handwriting_results=None, eye_results=None):
        """
        Combine handwriting and eye tracking results using simple average.

        Args:
            handwriting_results (dict): Output from handwriting model
            eye_results (dict): Output from eye tracking model

        Returns:
            dict: Combined prediction results
        """

        try:
            # Default probabilities
            hw_prob = 0.0
            eye_prob = 0.0

            # Extract handwriting probability
            if handwriting_results:
                hw_prob = handwriting_results.get('probability_dyslexic', 0.0)

            # Extract eye tracking probability
            if eye_results:
                eye_prob = eye_results.get('probability_dyslexic', 0.0)

            # Count available inputs
            count = 0
            if handwriting_results:
                count += 1
            if eye_results:
                count += 1

            if count == 0:
                logger.error("No input data provided for combined analysis")
                return {"error": "No input data provided"}

            # Compute average
            combined_prob = (hw_prob + eye_prob) / count

            # Final classification
            if combined_prob >= 0.5:
                label = "Dyslexic"
                risk_level = "High"
            else:
                label = "Non-Dyslexic"
                risk_level = "Low"

            # Confidence = distance from decision boundary (optional improvement)
            confidence = abs(combined_prob - 0.5) * 2  # scale to [0,1]

            result = {
                "combined_prediction": {
                    "label": label,
                    "combined_probability": combined_prob,
                    # "confidence": confidence,
                    "risk_level": risk_level,
                    # "modality_contributions": {
                    #     "handwriting": {
                    #         "probability": hw_prob
                    #     },
                    #     "eye_tracking": {
                    #         "probability": eye_prob
                    #     }
                    # }
                },
                "recommendations": self.generate_recommendations(label, combined_prob)
            }

            logger.info(
                f"Combined result: {label}, Probability: {combined_prob:.4f}"
            )

            return result

        except Exception as e:
            logger.error(f"Error in combined analysis: {str(e)}")
            return {"error": str(e)}

    def generate_recommendations(self, label, probability):
        """
        Generate recommendations based on prediction.

        Args:
            label (str): Dyslexic / Non-Dyslexic
            probability (float): Combined probability

        Returns:
            list: Recommendations
        """

        recommendations = []

        if label == "Dyslexic":
            recommendations.extend([
                "Consult an educational psychologist for formal assessment",
                "Conduct detailed reading and writing evaluation",
                "Consider eye movement and vision assessment",
                "Start structured literacy intervention programs",
                "Use assistive technologies (text-to-speech, audiobooks)",
                "Provide academic accommodations if needed"
            ])

            # Strong case
            if probability > 0.75:
                recommendations.append(
                    "High likelihood detected – prioritize early intervention"
                )

        else:
            recommendations.extend([
                "No strong indicators of dyslexia detected",
                "Maintain regular learning practices",
                "Monitor reading and writing progress",
                "If concerns persist, consult a specialist"
            ])

            # Borderline case
            if 0.4 <= probability < 0.5:
                recommendations.append(
                    "Borderline case – consider professional screening for confirmation"
                )

        return recommendations
# class CombinedDyslexiaAnalyzer:
#     """
#     Integrated analyzer combining eye movement and handwriting analysis.

#     Provides comprehensive dyslexia assessment by fusing multiple
#     diagnostic modalities for improved accuracy and reliability.
#     """

#     def __init__(self):
#         """Initialize the combined analyzer."""
#         # Initialize components
#         self.eye_tracker = EyeTracker()
#         self.task_manager = VisualTaskManager(self.eye_tracker)
#         self.gaze_analyzer = GazeAnalyzer(1280, 720)  # Default screen size
#         # ensemble classifier for eye movement
#         self.eye_classifier = EyeMovementEnsemble()
#         # optionally load pretrained ensemble if available
#         try:
#             ensemble_path = os.path.join(MODEL_DIR, 'eye_movement_ensemble.pkl')
#             if os.path.exists(ensemble_path):
#                 # EyeMovementEnsemble doesn't have built-in loading yet
#                 logger.info(f"Pretrained ensemble model found at {ensemble_path}")
#         except Exception:
#             pass

#         # Load or create combined model
#         self.combined_model_path = os.path.join(MODEL_DIR, 'combined_dyslexia_model.pkl')
#         self.combined_scaler_path = os.path.join(MODEL_DIR, 'combined_scaler.pkl')

#         self.combined_model = None
#         self.combined_scaler = None
#         self._load_combined_model()

#         # Analysis weights (can be adjusted based on validation)
#         self.weights = {
#             'eye_movement': 0.6,
#             'handwriting': 0.4
#         }

#         logger.info("CombinedDyslexiaAnalyzer initialized")

#     def _load_combined_model(self):
#         """Load the combined analysis model if it exists."""
#         try:
#             if os.path.exists(self.combined_model_path):
#                 self.combined_model = joblib.load(self.combined_model_path)
#                 logger.info("Combined model loaded successfully")
#             else:
#                 logger.info("Combined model not found, will use weighted ensemble")

#             if os.path.exists(self.combined_scaler_path):
#                 self.combined_scaler = joblib.load(self.combined_scaler_path)
#                 logger.info("Combined scaler loaded successfully")

#         except Exception as e:
#             logger.error(f"Error loading combined model: {str(e)}")
#             self.combined_model = None
#             self.combined_scaler = None

#     def _create_combined_model(self):
#         """Create a combined model from individual predictions."""
#         # This would be trained on combined datasets
#         # For now, we'll use weighted ensemble
#         pass

#     def run_complete_assessment(self, handwriting_results: Optional[Dict] = None) -> Dict:
#         """
#         Run complete dyslexia assessment combining eye movement and handwriting analysis.

#         Args:
#             handwriting_results (Dict): Results from handwriting analysis (optional)

#         Returns:
#             Dict: Comprehensive assessment results
#         """
#         logger.info("Starting complete dyslexia assessment")

#         assessment_results = {
#             'timestamp': datetime.now().isoformat(),
#             'assessment_type': 'combined',
#             'eye_movement_results': None,
#             'handwriting_results': handwriting_results,
#             'combined_prediction': None,
#             'confidence_score': 0.0,
#             'recommendations': []
#         }

#         try:
#             # Run eye movement assessment
#             eye_results = self._run_eye_assessment()
#             assessment_results['eye_movement_results'] = eye_results

#             # Combine results
#             if handwriting_results:
#                 combined_results = self._combine_assessments(eye_results, handwriting_results)
#                 assessment_results['combined_prediction'] = combined_results
#                 assessment_results['confidence_score'] = combined_results.get('confidence', 0.0)
#             else:
#                 # Use only eye movement results
#                 assessment_results['combined_prediction'] = eye_results.get('prediction', {})
#                 assessment_results['confidence_score'] = eye_results.get('prediction', {}).get('confidence', 0.0)

#             # Generate recommendations
#             assessment_results['recommendations'] = self._generate_recommendations(assessment_results)

#             logger.info("Complete assessment finished successfully")

#         except Exception as e:
#             logger.error(f"Assessment failed: {str(e)}")
#             assessment_results['error'] = str(e)

#         return assessment_results

#     def _run_eye_assessment(self) -> Dict:
#         """
#         Run eye movement assessment.

#         Returns:
#             Dict: Eye movement analysis results
#         """
#         logger.info("Running eye movement assessment")

#         eye_results = {
#             'task_results': [],
#             'features': {},
#             'prediction': {},
#             'confidence': 0.0
#         }

#         try:
#             # Run multiple tasks for comprehensive assessment
#             tasks_to_run = [
#                 TaskType.OBJECT_TRACKING,
#                 TaskType.DOT_FOLLOWING,
#                 TaskType.PATTERN_TRACKING
#             ]

#             all_features = []
#             task_predictions = []

#             for task_type in tasks_to_run:
#                 logger.info(f"Running task: {task_type.value}")

#                 # Run task
#                 task_result = self.task_manager.run_task(task_type)

#                 if task_result:
#                     eye_results['task_results'].append(task_result)

#                     # Extract features
#                     gaze_data = task_result.get('gaze_data', [])
#                     features = self.gaze_analyzer.analyze_gaze_data(gaze_data, task_result)

#                     if features is not None and (isinstance(features, dict) and len(features) > 0):
#                         all_features.append(features)

#                         # Get prediction for this task
#                         prediction = self.eye_classifier.predict_single(features)
#                         task_predictions.append(prediction)

#             # Aggregate features across tasks
#             if all_features:
#                 eye_results['features'] = self._aggregate_features(all_features)

#                 # Aggregate predictions
#                 if task_predictions:
#                     eye_results['prediction'] = self._aggregate_predictions(task_predictions)
#                     eye_results['confidence'] = eye_results['prediction'].get('confidence', 0.0)

#             logger.info("Eye movement assessment completed")

#         except Exception as e:
#             logger.error(f"Eye assessment failed: {str(e)}")
#             eye_results['error'] = str(e)

#         return eye_results

#     def _aggregate_features(self, feature_list: List[Dict]) -> Dict:
#         """
#         Aggregate features across multiple tasks.

#         Args:
#             feature_list (List[Dict]): List of feature dictionaries from different tasks

#         Returns:
#             Dict: Aggregated features
#         """
#         if not feature_list:
#             return {}

#         # Convert to DataFrame for easier aggregation
#         df = pd.DataFrame(feature_list)

#         # Calculate mean, std, min, max for each feature
#         aggregated = {}

#         for column in df.columns:
#             if df[column].dtype in ['float64', 'int64']:
#                 aggregated[f'{column}_mean'] = df[column].mean()
#                 aggregated[f'{column}_std'] = df[column].std()
#                 aggregated[f'{column}_min'] = df[column].min()
#                 aggregated[f'{column}_max'] = df[column].max()

#         # Add task count
#         aggregated['num_tasks_completed'] = len(feature_list)

#         return aggregated

#     def _aggregate_predictions(self, predictions: List[Dict]) -> Dict:
#         """
#         Aggregate predictions from multiple tasks.

#         Args:
#             predictions (List[Dict]): List of prediction dictionaries

#         Returns:
#             Dict: Aggregated prediction
#         """
#         if not predictions:
#             return {}

#         # Extract probabilities
#         probabilities = [p.get('dyslexia_probability', 0.5) for p in predictions]
#         confidences = [p.get('confidence', 0.5) for p in predictions]

#         # Weighted average based on confidence
#         total_weight = sum(confidences)
#         if total_weight > 0:
#             weighted_prob = sum(p * c for p, c in zip(probabilities, confidences)) / total_weight
#         else:
#             weighted_prob = np.mean(probabilities)

#         # Determine risk level
#         if weighted_prob < 0.3:
#             risk_level = 'low'
#         elif weighted_prob < 0.7:
#             risk_level = 'moderate'
#         else:
#             risk_level = 'high'

#         # Overall confidence
#         avg_confidence = np.mean(confidences)

#         return {
#             'dyslexia_probability': weighted_prob,
#             'risk_level': risk_level,
#             'confidence': avg_confidence,
#             'num_predictions': len(predictions)
#         }

#     def _combine_assessments(self, eye_results: Dict, handwriting_results: Dict) -> Dict:
#         """
#         Combine eye movement and handwriting assessment results.

#         Args:
#             eye_results (Dict): Eye movement analysis results
#             handwriting_results (Dict): Handwriting analysis results

#         Returns:
#             Dict: Combined assessment results
#         """
#         logger.info("Combining eye movement and handwriting assessments")

#         combined_results = {
#             'combined_probability': 0.0,
#             'risk_level': 'unknown',
#             'confidence': 0.0,
#             'modality_contributions': {}
#         }

#         try:
#             # Extract probabilities
#             eye_prob = eye_results.get('prediction', {}).get('dyslexia_probability', 0.5)
#             eye_conf = eye_results.get('prediction', {}).get('confidence', 0.5)

#             hw_prob = handwriting_results.get('dyslexia_probability', 0.5)
#             hw_conf = handwriting_results.get('confidence', 0.5)


#             # Use average of handwriting and eye movement probabilities for combined result
#             combined_prob = (eye_prob + hw_prob) / 2
#             combined_conf = min(eye_conf, hw_conf)

#             # Determine risk level
#             if combined_prob < 0.3:
#                 risk_level = 'low'
#             elif combined_prob < 0.7:
#                 risk_level = 'moderate'
#             else:
#                 risk_level = 'high'

#             combined_results.update({
#                 'combined_probability': combined_prob,
#                 'risk_level': risk_level,
#                 'confidence': combined_conf,
#                 'modality_contributions': {
#                     'eye_movement': {
#                         'probability': eye_prob,
#                         'confidence': eye_conf,
#                         'weight': self.weights['eye_movement']
#                     },
#                     'handwriting': {
#                         'probability': hw_prob,
#                         'confidence': hw_conf,
#                         'weight': self.weights['handwriting']
#                     }
#                 }
#             })

#         except Exception as e:
#             logger.error(f"Error combining assessments: {str(e)}")
#             combined_results['error'] = str(e)

#         return combined_results

#     def _weighted_ensemble(self, probabilities: List[float], confidences: List[float]) -> float:
#         """
#         Calculate weighted ensemble probability.

#         Args:
#             probabilities (List[float]): List of probabilities from different modalities
#             confidences (List[float]): List of confidence scores

#         Returns:
#             float: Weighted ensemble probability
#         """
#         weights = [self.weights['eye_movement'], self.weights['handwriting']]

#         # Adjust weights by confidence
#         adjusted_weights = [w * c for w, c in zip(weights, confidences)]

#         total_weight = sum(adjusted_weights)
#         if total_weight > 0:
#             weighted_prob = sum(p * w for p, w in zip(probabilities, adjusted_weights)) / total_weight
#         else:
#             weighted_prob = np.mean(probabilities)

#         return weighted_prob

#     def _prepare_combined_features(self, eye_results: Dict, handwriting_results: Dict) -> Optional[List[float]]:
#         """
#         Prepare feature vector for combined model.

#         Args:
#             eye_results (Dict): Eye movement results
#             handwriting_results (Dict): Handwriting results

#         Returns:
#             List[float]: Combined feature vector or None if insufficient data
#         """
#         try:
#             # Extract key features from eye results
#             eye_features = eye_results.get('features', {})

#             # Extract key features from handwriting results
#             hw_features = handwriting_results.get('features', {})

#             # Combine features (this would need to be defined based on available features)
#             combined_features = []

#             # Eye movement features
#             eye_feature_names = [
#                 'mean_fixation_duration_mean', 'mean_saccade_length_mean',
#                 'num_regressions_mean', 'blink_rate_mean', 'pursuit_accuracy_mean'
#             ]

#             for feature_name in eye_feature_names:
#                 combined_features.append(eye_features.get(feature_name, 0.0))

#             # Handwriting features (placeholder - would need actual feature names)
#             hw_feature_names = [
#                 'letter_spacing_variability', 'stroke_pressure_consistency',
#                 'writing_speed_variability', 'letter_formation_accuracy'
#             ]

#             for feature_name in hw_feature_names:
#                 combined_features.append(hw_features.get(feature_name, 0.0))

#             return combined_features

#         except Exception as e:
#             logger.error(f"Error preparing combined features: {str(e)}")
#             return None

#     def _generate_recommendations(self, assessment_results: Dict) -> List[str]:
#         """
#         Generate personalized recommendations based on assessment results.

#         Args:
#             assessment_results (Dict): Complete assessment results

#         Returns:
#             List[str]: List of recommendations
#         """
#         recommendations = []

#         try:
#             combined_prediction = assessment_results.get('combined_prediction', {})
#             risk_level = combined_prediction.get('risk_level', 'unknown')
#             confidence = combined_prediction.get('confidence', 0.0)

#             # Base recommendations
#             if risk_level == 'high':
#                 recommendations.extend([
#                     "Consider comprehensive dyslexia evaluation by a qualified specialist",
#                     "Implement intensive reading intervention programs",
#                     "Regular monitoring of reading and writing progress",
#                     "Consider assistive technology tools for reading and writing"
#                 ])
#             elif risk_level == 'moderate':
#                 recommendations.extend([
#                     "Monitor reading and writing development closely",
#                     "Consider targeted interventions for identified difficulties",
#                     "Regular practice with phonics and reading comprehension",
#                     "Use multi-sensory learning approaches"
#                 ])
#             else:  # low risk
#                 recommendations.extend([
#                     "Continue regular reading and writing practice",
#                     "Monitor for any emerging difficulties",
#                     "Maintain supportive learning environment"
#                 ])

#             # Modality-specific recommendations
#             eye_results = assessment_results.get('eye_movement_results', {})
#             if eye_results and 'features' in eye_results:
#                 eye_features = eye_results['features']

#                 # Check for specific eye movement patterns
#                 if eye_features.get('num_regressions_mean', 0) > 10:
#                     recommendations.append("Practice smooth eye tracking exercises")

#                 if eye_features.get('mean_fixation_duration_mean', 0) > 0.5:
#                     recommendations.append("Work on reducing fixation duration through targeted exercises")

#             # Confidence-based recommendations
#             if confidence < 0.6:
#                 recommendations.append("Consider additional testing for more definitive results")

#         except Exception as e:
#             logger.error(f"Error generating recommendations: {str(e)}")
#             recommendations = ["Consult with a qualified specialist for comprehensive evaluation"]

#         return recommendations

#     def save_assessment_results(self, results: Dict, filename: Optional[str] = None) -> str:
#         """
#         Save assessment results to file.

#         Args:
#             results (Dict): Assessment results to save
#             filename (str): Optional filename (auto-generated if not provided)

#         Returns:
#             str: Path to saved file
#         """
#         if not filename:
#             timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#             filename = f"combined_assessment_{timestamp}.json"

#         filepath = os.path.join(LOGS_DIR, filename)

#         try:
#             with open(filepath, 'w') as f:
#                 json.dump(results, f, indent=2, default=str)

#             logger.info(f"Assessment results saved to {filepath}")
#             return filepath

#         except Exception as e:
#             logger.error(f"Error saving results: {str(e)}")
#             return ""

#     def load_assessment_results(self, filepath: str) -> Optional[Dict]:
#         """
#         Load assessment results from file.

#         Args:
#             filepath (str): Path to results file

#         Returns:
#             Dict: Loaded assessment results or None if failed
#         """
#         try:
#             with open(filepath, 'r') as f:
#                 results = json.load(f)

#             logger.info(f"Assessment results loaded from {filepath}")
#             return results

#         except Exception as e:
#             logger.error(f"Error loading results: {str(e)}")
#             return None


# class DyslexiaAssessmentPipeline:
#     """
#     Complete pipeline for dyslexia assessment combining all modalities.
#     """

#     def __init__(self):
#         """Initialize the assessment pipeline."""
#         self.combined_analyzer = CombinedDyslexiaAnalyzer()
#         self.interface = EyeTrackingInterface()

#     def run_full_assessment(self, handwriting_data: Optional[Any] = None) -> Dict:
#         """
#         Run full assessment pipeline.

#         Args:
#             handwriting_data: Handwriting analysis data (format depends on handwriting module)

#         Returns:
#             Dict: Complete assessment results
#         """
#         logger.info("Starting full dyslexia assessment pipeline")

#         # Placeholder for handwriting analysis (would integrate with actual handwriting module)
#         handwriting_results = None
#         if handwriting_data:
#             # This would call the handwriting analysis module
#             handwriting_results = self._analyze_handwriting(handwriting_data)

#         # Run combined analysis
#         results = self.combined_analyzer.run_complete_assessment(handwriting_results)

#         # Save results
#         self.combined_analyzer.save_assessment_results(results)

#         # Display results
#         self._display_results(results)

#         return results

#     def _analyze_handwriting(self, handwriting_data: Any) -> Dict:
#         """
#         Analyze handwriting data (placeholder for integration).

#         Args:
#             handwriting_data: Handwriting data

#         Returns:
#             Dict: Handwriting analysis results
#         """
#         # This would integrate with the actual handwriting analysis module
#         # For now, return placeholder results
#         return {
#             'dyslexia_probability': 0.4,
#             'confidence': 0.7,
#             'features': {
#                 'letter_spacing_variability': 0.2,
#                 'stroke_pressure_consistency': 0.8,
#                 'writing_speed_variability': 0.3,
#                 'letter_formation_accuracy': 0.9
#             }
#         }

#     def _display_results(self, results: Dict):
#         """Display assessment results using the interface."""
#         try:
#             # Use the analysis dashboard
#             from eye_interface import display_analysis_dashboard
#             display_analysis_dashboard(results.get('eye_movement_results'), results.get('handwriting_results'))

#         except Exception as e:
#             logger.error(f"Error displaying results: {str(e)}")


# def run_combined_assessment(handwriting_data: Optional[Any] = None) -> Dict:
#     """
#     Convenience function to run combined dyslexia assessment.

#     Args:
#         handwriting_data: Optional handwriting data for combined analysis

#     Returns:
#         Dict: Assessment results
#     """
#     pipeline = DyslexiaAssessmentPipeline()
#     return pipeline.run_full_assessment(handwriting_data)


# if __name__ == "__main__":
#     # Run standalone assessment
#     results = run_combined_assessment()
#     print("Assessment completed!")
#     print(f"Risk Level: {results.get('combined_prediction', {}).get('risk_level', 'unknown')}")
#     print(f"Probability: {results.get('combined_prediction', {}).get('combined_probability', 0):.2f}")