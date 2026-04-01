"""
Eye Movement ML Model
=====================

This module trains and uses machine learning models to predict dyslexia
risk based on eye movement patterns and features.

Models supported:
- Random Forest
- Support Vector Machine (SVM)
- Neural Network
- Gradient Boosting

Author: ML Team
Date: 2026
"""

import numpy as np
import pandas as pd
import logging
import os
import joblib
from typing import Dict, List, Tuple, Optional, Any
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from scipy import stats
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from .config import LOGS_DIR, MODEL_DIR

# Setup logging
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, 'eye_ml_model.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EyeMovementClassifier:
    """
    Machine learning classifier for dyslexia prediction based on eye movements.

    Supports multiple ML algorithms and provides comprehensive evaluation.
    """

    def __init__(self, model_type='random_forest', random_state=42):
        """
        Initialize the classifier.

        Args:
            model_type (str): Type of ML model ('random_forest', 'svm', 'neural_net', 'gradient_boosting')
            random_state (int): Random seed for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.is_trained = False

        # Model parameters
        self.model_params = {
            'random_forest': {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'random_state': random_state
            },
            'svm': {
                'C': 1.0,
                'kernel': 'rbf',
                'gamma': 'scale',
                'probability': True,
                'random_state': random_state
            },
            'gradient_boosting': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 3,
                'random_state': random_state
            },
            'neural_net': {
                'hidden_layer_sizes': (100, 50),
                'activation': 'relu',
                'solver': 'adam',
                'alpha': 0.0001,
                'learning_rate': 'constant',
                'max_iter': 1000,
                'random_state': random_state
            }
        }

        logger.info(f"EyeMovementClassifier initialized with {model_type} model")

    def _create_model(self):
        """Create the ML model based on type."""
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(**self.model_params['random_forest'])
        elif self.model_type == 'svm':
            self.model = SVC(**self.model_params['svm'])
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(**self.model_params['gradient_boosting'])
        elif self.model_type == 'neural_net':
            self.model = MLPClassifier(**self.model_params['neural_net'])
        elif self.model_type == 'deep_neural_net':
            self.model = self._create_deep_neural_network()
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def _create_deep_neural_network(self) -> Sequential:
        """Create a deep neural network using TensorFlow/Keras."""
        model = Sequential([
            Dense(128, activation='relu', input_shape=(None,)),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC()]
        )

        return model

    def train(self, X: np.ndarray, y: np.ndarray, feature_names: Optional[List[str]] = None,
              validation_split=0.2) -> Dict:
        """
        Train the classifier.

        Args:
            X (np.ndarray): Feature matrix
            y (np.ndarray): Target labels (0=non-dyslexic, 1=dyslexic)
            feature_names (List[str]): Names of features
            validation_split (float): Validation split ratio

        Returns:
            Dict: Training results and metrics
        """
        logger.info(f"Training {self.model_type} model with {len(X)} samples")

        # Store feature names
        if feature_names:
            self.feature_names = feature_names

        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=self.random_state, stratify=y
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        # Create and train model
        self._create_model()

        if self.model_type == 'deep_neural_net':
            # Train Keras model
            early_stopping = EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            )

            history = self.model.fit(
                X_train_scaled, y_train,
                validation_data=(X_val_scaled, y_val),
                epochs=100,
                batch_size=32,
                callbacks=[early_stopping],
                verbose=0
            )

            # Get predictions
            y_pred_proba = self.model.predict(X_val_scaled).flatten()
            y_pred = (y_pred_proba >= 0.5).astype(int)

        else:
            # Train sklearn model
            self.model.fit(X_train_scaled, y_train)

            # Get predictions
            y_pred_proba = self.model.predict_proba(X_val_scaled)[:, 1]
            y_pred = self.model.predict(X_val_scaled)

        # Calculate metrics
        metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)

        self.is_trained = True

        training_results = {
            'model_type': self.model_type,
            'training_samples': len(X_train),
            'validation_samples': len(X_val),
            'feature_count': X.shape[1],
            'metrics': metrics
        }

        logger.info(f"Model training completed. Validation accuracy: {metrics['accuracy']:.4f}")
        return training_results

    def predict(self, X: np.ndarray) -> Dict:
        """
        Make predictions on new data.

        Args:
            X (np.ndarray): Feature matrix

        Returns:
            Dict: Prediction results
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before making predictions")

        # Scale features
        X_scaled = self.scaler.transform(X)

        if self.model_type == 'deep_neural_net':
            # Keras model prediction
            probabilities = self.model.predict(X_scaled).flatten()
        else:
            # sklearn model prediction
            probabilities = self.model.predict_proba(X_scaled)[:, 1]

        predictions = (probabilities >= 0.5).astype(int)

        # Determine risk level
        risk_levels = []
        for prob in probabilities:
            if prob < 0.3:
                risk_levels.append('low')
            elif prob < 0.7:
                risk_levels.append('moderate')
            else:
                risk_levels.append('high')

        return {
            'predictions': predictions.tolist(),
            'probabilities': probabilities.tolist(),
            'risk_levels': risk_levels,
            'confidence_scores': np.abs(probabilities - 0.5).tolist()
        }

    def predict_single(self, features: Dict) -> Dict:
        """
        Make prediction for a single sample.

        Args:
            features (Dict): Feature dictionary

        Returns:
            Dict: Prediction result
        """
        # Convert features to array
        if self.feature_names:
            # Use predefined feature order
            feature_values = [features.get(name, 0) for name in self.feature_names]
        else:
            # Use all features in arbitrary order
            feature_values = list(features.values())

        X = np.array([feature_values])

        results = self.predict(X)

        return {
            'dyslexic_prediction': bool(results['predictions'][0]),
            'dyslexia_probability': float(results['probabilities'][0]),
            'risk_level': results['risk_levels'][0],
            'confidence': float(results['confidence_scores'][0])
        }

    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv_folds=5) -> Dict:
        """
        Perform cross-validation.

        Args:
            X (np.ndarray): Feature matrix
            y (np.ndarray): Target labels
            cv_folds (int): Number of CV folds

        Returns:
            Dict: Cross-validation results
        """
        logger.info(f"Performing {cv_folds}-fold cross-validation")

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Create model for CV
        self._create_model()

        if self.model_type == 'deep_neural_net':
            # For Keras models, use simple train/test split approximation
            scores = []
            for _ in range(cv_folds):
                X_train, X_test, y_train, y_test = train_test_split(
                    X_scaled, y, test_size=0.2, random_state=self.random_state
                )

                self._create_model()  # Recreate model
                self.model.fit(X_train, y_train, epochs=50, verbose=0)
                score = self.model.evaluate(X_test, y_test, verbose=0)[1]
                scores.append(score)
        else:
            # sklearn cross-validation
            scores = cross_val_score(self.model, X_scaled, y, cv=cv_folds, scoring='accuracy')

        return {
            'mean_accuracy': float(np.mean(scores)),
            'std_accuracy': float(np.std(scores)),
            'cv_scores': scores.tolist(),
            'cv_folds': cv_folds
        }

    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                          y_pred_proba: np.ndarray) -> Dict:
        """
        Calculate comprehensive evaluation metrics.

        Args:
            y_true (np.ndarray): True labels
            y_pred (np.ndarray): Predicted labels
            y_pred_proba (np.ndarray): Prediction probabilities

        Returns:
            Dict: Evaluation metrics
        """
        return {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, zero_division=0)),
            'f1_score': float(f1_score(y_true, y_pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y_true, y_pred_proba)),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """
        Get feature importance scores.

        Returns:
            Dict: Feature importance mapping (feature_name -> importance)
        """
        if not self.is_trained or self.model_type not in ['random_forest', 'gradient_boosting']:
            return None

        if hasattr(self.model, 'feature_importances_'):
            importance_scores = self.model.feature_importances_

            if self.feature_names:
                return dict(zip(self.feature_names, importance_scores))
            else:
                return {f'feature_{i}': score for i, score in enumerate(importance_scores)}

        return None

    def save_model(self, filepath: str):
        """
        Save the trained model to disk.

        Args:
            filepath (str): Path to save the model
        """
        if not self.is_trained:
            raise RuntimeError("Cannot save untrained model")

        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        model_data = {
            'model_type': self.model_type,
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained,
            'model_params': self.model_params[self.model_type]
        }

        if self.model_type == 'deep_neural_net':
            # Save Keras model separately
            model_path = filepath.replace('.pkl', '.h5')
            self.model.save(model_path)
            model_data['keras_model_path'] = model_path
            model_data['model'] = None  # Don't pickle Keras model

        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """
        Load a trained model from disk.

        Args:
            filepath (str): Path to the saved model
        """
        model_data = joblib.load(filepath)

        self.model_type = model_data['model_type']
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.is_trained = model_data['is_trained']

        if self.model_type == 'deep_neural_net' and 'keras_model_path' in model_data:
            self.model = tf.keras.models.load_model(model_data['keras_model_path'])

        logger.info(f"Model loaded from {filepath}")

    def generate_synthetic_training_data(self, n_samples=1000, n_features=20) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic training data for testing.

        Args:
            n_samples (int): Number of samples to generate
            n_features (int): Number of features

        Returns:
            Tuple[np.ndarray, np.ndarray]: Features and labels
        """
        np.random.seed(self.random_state)

        # Generate features with some correlation to dyslexia
        X = np.random.randn(n_samples, n_features)

        # Add dyslexia-specific patterns
        dyslexia_indices = np.random.choice(n_samples, size=n_samples//2, replace=False)

        # Dyslexic individuals tend to have:
        # - Longer fixation durations
        # - More frequent regressions
        # - Lower smooth pursuit accuracy
        # - Higher blink rates

        # apply adjustments only if the column exists
        if n_features > 0:
            X[dyslexia_indices, 0] += 2  # Longer fixation duration
        if n_features > 1:
            X[dyslexia_indices, 1] += 1  # More regressions
        if n_features > 2:
            X[dyslexia_indices, 2] -= 1  # Lower pursuit accuracy
        if n_features > 3:
            X[dyslexia_indices, 3] += 1  # Higher blink rate

        # Add noise
        X += np.random.randn(n_samples, n_features) * 0.5

        # Generate labels
        y = np.zeros(n_samples)
        y[dyslexia_indices] = 1

        # Create feature names
        feature_names = [
            'mean_fixation_duration', 'num_regressions', 'pursuit_accuracy',
            'blink_rate', 'saccade_length', 'fixation_count', 'velocity_std',
            'regression_rate', 'smooth_pursuit_error', 'blink_duration_mean'
        ] + [f'feature_{i}' for i in range(10)]

        self.feature_names = feature_names[:n_features]

        return X, y.astype(int)


class EyeMovementEnsemble:
    """
    Ensemble of multiple ML models for improved prediction accuracy.
    """

    def __init__(self, model_types=['random_forest', 'svm', 'gradient_boosting']):
        """
        Initialize ensemble classifier.

        Args:
            model_types (List[str]): Types of models to include in ensemble
        """
        self.model_types = model_types
        self.models = {}
        self.scaler = StandardScaler()
        self.is_trained = False

        for model_type in model_types:
            self.models[model_type] = EyeMovementClassifier(model_type)

        logger.info(f"EyeMovementEnsemble initialized with {len(model_types)} models")

    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict:
        """
        Train all models in the ensemble.

        Args:
            X (np.ndarray): Feature matrix
            y (np.ndarray): Target labels
            **kwargs: Training parameters

        Returns:
            Dict: Training results for all models
        """
        logger.info("Training ensemble models")

        # Scale features once for all models
        X_scaled = self.scaler.fit_transform(X)

        results = {}
        for model_type, model in self.models.items():
            logger.info(f"Training {model_type} model")
            model.scaler = self.scaler  # Use shared scaler
            results[model_type] = model.train(X_scaled, y, **kwargs)

        self.is_trained = True

        # Calculate ensemble performance
        ensemble_results = self._evaluate_ensemble(X, y)

        return {
            'individual_results': results,
            'ensemble_results': ensemble_results
        }

    def predict(self, X: np.ndarray) -> Dict:
        """
        Make ensemble predictions.

        Args:
            X (np.ndarray): Feature matrix

        Returns:
            Dict: Ensemble prediction results
        """
        if not self.is_trained:
            raise RuntimeError("Ensemble must be trained before making predictions")

        X_scaled = self.scaler.transform(X)

        # Get predictions from all models
        all_predictions = []
        all_probabilities = []

        for model in self.models.values():
            result = model.predict(X_scaled)
            all_predictions.append(result['predictions'])
            all_probabilities.append(result['probabilities'])

        # Ensemble voting
        predictions_array = np.array(all_predictions)
        probabilities_array = np.array(all_probabilities)

        # Majority voting for predictions
        ensemble_predictions = stats.mode(predictions_array, axis=0)[0].flatten()

        # Average probabilities
        ensemble_probabilities = np.mean(probabilities_array, axis=0)

        # Determine risk levels
        risk_levels = []
        for prob in ensemble_probabilities:
            if prob < 0.3:
                risk_levels.append('low')
            elif prob < 0.7:
                risk_levels.append('moderate')
            else:
                risk_levels.append('high')

        return {
            'predictions': ensemble_predictions.tolist(),
            'probabilities': ensemble_probabilities.tolist(),
            'risk_levels': risk_levels,
            'confidence_scores': np.abs(ensemble_probabilities - 0.5).tolist(),
            'individual_predictions': {
                model_type: preds
                for model_type, preds in zip(self.models.keys(), all_predictions)
            }
        }

    def _evaluate_ensemble(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Evaluate ensemble performance.

        Args:
            X (np.ndarray): Feature matrix
            y (np.ndarray): Target labels

        Returns:
            Dict: Ensemble evaluation metrics
        """
        X_scaled = self.scaler.transform(X)
        results = self.predict(X_scaled)

        y_pred = np.array(results['predictions'])
        y_pred_proba = np.array(results['probabilities'])

        return {
            'accuracy': float(accuracy_score(y, y_pred)),
            'precision': float(precision_score(y, y_pred, zero_division=0)),
            'recall': float(recall_score(y, y_pred, zero_division=0)),
            'f1_score': float(f1_score(y, y_pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y, y_pred_proba))
        }

    def predict_single(self, features: Dict) -> Dict:
        """Make a prediction for a single feature vector using the ensemble."""
        # if the ensemble hasn't been trained yet, create a quick synthetic training set
        if not self.is_trained:
            # use first submodel to generate data
            base_model = next(iter(self.models.values()))
            feature_count = len(features)
            X_syn, y_syn = base_model.generate_synthetic_training_data(
                n_samples=500, n_features=feature_count
            )
            # use feature names from provided dict if available
            self.train(X_syn, y_syn, feature_names=list(features.keys()))

        # determine ordering of features
        if hasattr(self, 'feature_names') and self.feature_names:
            values = [features.get(name, 0) for name in self.feature_names]
        else:
            values = list(features.values())

        X = np.array([values])
        results = self.predict(X)
        return {
            'dyslexic_prediction': bool(results['predictions'][0]),
            'dyslexia_probability': float(results['probabilities'][0]),
            'risk_level': results['risk_levels'][0],
            'confidence': float(results['confidence_scores'][0])
        }