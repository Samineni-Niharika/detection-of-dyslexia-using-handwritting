"""
Dyslexia Detection System - Source Package
============================================

This package contains all the core modules for the dyslexia detection system:

Modules:
- config.py: Configuration and hyperparameters
- data_preprocessing.py: Image loading, preprocessing, feature extraction
- model.py: CNN model architecture definition
- train.py: Training pipeline and model trainer
- evaluate.py: Evaluation metrics and visualization
- predict.py: Inference and prediction on new images
- generate_synthetic_data.py: Synthetic data generation for testing

Author: ML Team
Date: 2024
"""

__version__ = "1.0.0"
__author__ = "ML Team"

from .config import *
from .data_preprocessing import ImagePreprocessor, DataAugmentationGenerator
from .model import DyslexiaCNNModel
from .train import ModelTrainer
from .evaluate import ModelEvaluator
from .predict import DyslexiaPredictor

__all__ = [
    'ImagePreprocessor',
    'DataAugmentationGenerator',
    'DyslexiaCNNModel',
    'ModelTrainer',
    'ModelEvaluator',
    'DyslexiaPredictor'
]
