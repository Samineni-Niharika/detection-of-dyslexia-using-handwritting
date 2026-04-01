"""
Model Evaluation Module
=======================

This module handles model evaluation using various metrics:
- Accuracy: Overall correctness
- Precision: True positives / (True positives + False positives)
- Recall: True positives / (True positives + False negatives)
- F1-Score: Harmonic mean of Precision and Recall
- Confusion Matrix: Detailed breakdown of predictions
- ROC-AUC: Receiver Operating Characteristic

Author: ML Team
Date: 2024
"""

import numpy as np
import logging
import os
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, auc, classification_report,
    ConfusionMatrixDisplay
)
import json

from .config import CLASS_LABELS, LOGS_DIR

# Setup logging
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, 'evaluation.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation using multiple metrics.
    
    Provides:
    - Confusion matrix
    - Classification metrics (accuracy, precision, recall, F1)
    - ROC curve and AUC score
    - Detailed classification report
    """
    
    def __init__(self, model, threshold=0.5):
        """
        Initialize the ModelEvaluator.
        
        Args:
            model: Trained keras/tensorflow model
            threshold (float): Classification threshold for binary predictions
        """
        self.model = model
        self.threshold = threshold
        self.results = {}
        
        logger.info(f"ModelEvaluator initialized with threshold={threshold}")
    
    def evaluate(self, test_images, test_labels):
        """
        Evaluate model on test set.
        
        Args:
            test_images (np.ndarray): Test images
            test_labels (np.ndarray): True test labels
            
        Returns:
            dict: Dictionary with all evaluation metrics
        """
        logger.info(f"Evaluating model on {len(test_images)} test samples...")
        
        # Get predictions
        y_pred_proba = self.model.predict(test_images, verbose=0)
        y_pred = (y_pred_proba >= self.threshold).astype(int).flatten()
        y_true = test_labels.astype(int).flatten()
        
        # Calculate metrics
        self.results = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
            'classification_report': classification_report(y_true, y_pred, 
                                                          target_names=list(CLASS_LABELS.values()))
        }
        
        # Log results
        logger.info("="*50)
        logger.info("EVALUATION RESULTS")
        logger.info("="*50)
        logger.info(f"Accuracy:  {self.results['accuracy']:.4f}")
        logger.info(f"Precision: {self.results['precision']:.4f}")
        logger.info(f"Recall:    {self.results['recall']:.4f}")
        logger.info(f"F1-Score:  {self.results['f1_score']:.4f}")
        logger.info(f"ROC-AUC:   {self.results['roc_auc']:.4f}")
        logger.info("\nClassification Report:")
        logger.info(self.results['classification_report'])
        
        return self.results
    
    def get_confusion_matrix(self, test_images, test_labels):
        """
        Get confusion matrix.
        
        Args:
            test_images (np.ndarray): Test images
            test_labels (np.ndarray): True test labels
            
        Returns:
            np.ndarray: Confusion matrix
        """
        y_pred_proba = self.model.predict(test_images, verbose=0)
        y_pred = (y_pred_proba >= self.threshold).astype(int).flatten()
        y_true = test_labels.astype(int).flatten()
        
        cm = confusion_matrix(y_true, y_pred)
        return cm
    
    def plot_confusion_matrix(self, test_images, test_labels, save_path=None):
        """
        Plot and save confusion matrix.
        
        Args:
            test_images (np.ndarray): Test images
            test_labels (np.ndarray): True test labels
            save_path (str): Path to save plot
        """
        if save_path is None:
            save_path = LOGS_DIR
        
        # Get predictions
        y_pred_proba = self.model.predict(test_images, verbose=0)
        y_pred = (y_pred_proba >= self.threshold).astype(int).flatten()
        y_true = test_labels.astype(int).flatten()
        
        # Create confusion matrix plot
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, 
                                     display_labels=list(CLASS_LABELS.values()))
        
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(ax=ax, cmap='Blues', values_format='d')
        plt.title('Confusion Matrix - Dyslexia Detection', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(save_path, 'confusion_matrix.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix plot saved to {plot_path}")
        plt.close()
    
    def plot_roc_curve(self, test_images, test_labels, save_path=None):
        """
        Plot and save ROC curve.
        
        Args:
            test_images (np.ndarray): Test images
            test_labels (np.ndarray): True test labels
            save_path (str): Path to save plot
        """
        if save_path is None:
            save_path = LOGS_DIR
        
        # Get predictions
        y_pred_proba = self.model.predict(test_images, verbose=0).flatten()
        y_true = test_labels.astype(int).flatten()
        
        # Calculate ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        # Plot ROC curve
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=11)
        plt.ylabel('True Positive Rate', fontsize=11)
        plt.title('ROC Curve - Dyslexia Detection Model', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(save_path, 'roc_curve.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"ROC curve plot saved to {plot_path}")
        plt.close()
    
    def plot_metrics_comparison(self, save_path=None):
        """
        Plot comparison of all metrics.
        
        Args:
            save_path (str): Path to save plot
        """
        if not self.results:
            logger.warning("No evaluation results to plot. Run evaluate() first.")
            return
        
        if save_path is None:
            save_path = LOGS_DIR
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        values = [self.results[m] for m in metrics]
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        bars = ax.bar(metrics, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.4f}',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Formatting
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.grid(axis='y', alpha=0.3)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(save_path, 'metrics_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"Metrics comparison plot saved to {plot_path}")
        plt.close()
    
    def save_results(self, filepath=None):
        """
        Save evaluation results to JSON file.
        
        Args:
            filepath (str): Path to save results
        """
        if not self.results:
            logger.warning("No results to save.")
            return
        
        if filepath is None:
            filepath = os.path.join(LOGS_DIR, 'evaluation_results.json')
        
        # Create serializable results
        results_serializable = {
            'accuracy': float(self.results['accuracy']),
            'precision': float(self.results['precision']),
            'recall': float(self.results['recall']),
            'f1_score': float(self.results['f1_score']),
            'roc_auc': float(self.results['roc_auc']),
            'confusion_matrix': self.results['confusion_matrix'],
            'classification_report': self.results['classification_report']
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(results_serializable, f, indent=4)
        
        logger.info(f"Evaluation results saved to {filepath}")
    
    def print_results(self):
        """Print evaluation results to console."""
        if not self.results:
            print("No results to print. Run evaluate() first.")
            return
        
        print("\n" + "="*60)
        print("DYSLEXIA DETECTION MODEL - EVALUATION RESULTS")
        print("="*60)
        print(f"\nAccuracy:  {self.results['accuracy']:.4f}")
        print(f"Precision: {self.results['precision']:.4f}")
        print(f"Recall:    {self.results['recall']:.4f}")
        print(f"F1-Score:  {self.results['f1_score']:.4f}")
        print(f"ROC-AUC:   {self.results['roc_auc']:.4f}")
        
        print("\nConfusion Matrix:")
        cm = np.array(self.results['confusion_matrix'])
        print(f"  True Negatives:  {cm[0, 0]}")
        print(f"  False Positives: {cm[0, 1]}")
        print(f"  False Negatives: {cm[1, 0]}")
        print(f"  True Positives:  {cm[1, 1]}")
        
        print("\nClassification Report:")
        print(self.results['classification_report'])
        print("="*60 + "\n")


def interpret_metrics(accuracy, precision, recall, f1_score):
    """
    Interpret evaluation metrics and provide insights.
    
    Args:
        accuracy (float): Model accuracy
        precision (float): Precision score
        recall (float): Recall score
        f1_score (float): F1 score
        
    Returns:
        str: Interpretation of metrics
    """
    interpretation = f"""
    METRIC INTERPRETATION
    =====================
    
    Accuracy: {accuracy:.4f}
    - Overall correctness of predictions
    - Percentage of correctly classified samples
    
    Precision: {precision:.4f}
    - Of predicted dyslexic cases, how many were actually dyslexic
    - Important for reducing false alarms (incorrectly labeling non-dyslexic as dyslexic)
    
    Recall: {recall:.4f}
    - Of actual dyslexic cases, how many were correctly identified
    - Important for catching all dyslexic cases (minimizing missed diagnoses)
    
    F1-Score: {f1_score:.4f}
    - Harmonic mean of precision and recall
    - Better single metric when classes are imbalanced
    
    TRADE-OFF ANALYSIS:
    - High Precision, Low Recall: Model misses some dyslexic cases
    - Low Precision, High Recall: Model over-diagnoses (many false positives)
    - Goal: Balance precision and recall for clinical reliability
    """
    return interpretation
