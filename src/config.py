"""
Configuration File for Dyslexia Detection System
================================================

This file contains all hyperparameters and configuration settings
for the entire dyslexia detection pipeline.

Author: ML Team
Date: 2024
"""

import os

# ==================== PROJECT PATHS ====================
# Base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data directories
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
TRAIN_DATA_DIR = os.path.join(PROCESSED_DATA_DIR, 'train')
VAL_DATA_DIR = os.path.join(PROCESSED_DATA_DIR, 'val')
TEST_DATA_DIR = os.path.join(PROCESSED_DATA_DIR, 'test')

# Model directories
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'dyslexia_cnn_model.h5')
BEST_MODEL_PATH = os.path.join(MODEL_DIR, 'best_dyslexia_model.h5')

# Logs directory
LOGS_DIR = os.path.join(BASE_DIR, 'logs')

# ==================== IMAGE PREPROCESSING ====================
# Input image dimensions - standard size for CNN
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
IMAGE_CHANNELS = 3

# Image preprocessing parameters
NORMALIZE_MEAN = [0.485, 0.456, 0.406]  # ImageNet normalization values
NORMALIZE_STD = [0.229, 0.224, 0.225]

# ==================== DATA AUGMENTATION ====================
# Enable/disable data augmentation
USE_DATA_AUGMENTATION = True

# Augmentation parameters
AUGMENTATION_PARAMS = {
    'rotation_range': 15,           # Random rotation in degrees
    'width_shift_range': 0.1,       # Random horizontal shift
    'height_shift_range': 0.1,      # Random vertical shift
    'shear_range': 0.15,            # Shear transformation
    'zoom_range': 0.2,              # Random zoom
    'horizontal_flip': True,        # Allow horizontal flip
    'fill_mode': 'nearest'          # Mode for filling pixels
}

# ==================== DATASET SPLIT ====================
# Dataset split ratios
TRAIN_SPLIT = 0.6      # 60% for training
VAL_SPLIT = 0.2        # 20% for validation
TEST_SPLIT = 0.2       # 20% for testing

# Random seed for reproducibility
RANDOM_SEED = 42

# ==================== DATA INVERSION ====================
# Invert labels if folder structure is swapped (dyslexic folder has non-dyslexic images and vice versa)
INVERT_LABELS = False

# Invert prediction probabilities at inference (use if model was trained with inverted labels)
INVERT_PREDICTION = True

# ==================== CNN MODEL ARCHITECTURE ====================
# Model architecture parameters
BATCH_NORMALIZATION = True
DROPOUT_RATE = 0.5

# Number of filters in convolutional layers
CONV_FILTERS = [32, 64, 128, 256]

# ==================== TRAINING PARAMETERS ====================
# Training hyperparameters
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
OPTIMIZER = 'adam'              # adam, sgd, rmsprop
LOSS_FUNCTION = 'binary_crossentropy'

# Early stopping parameters
EARLY_STOPPING_PATIENCE = 10    # Stop if val_loss doesn't improve for 10 epochs
EARLY_STOPPING_MIN_DELTA = 0.0001

# Model checkpoint
SAVE_BEST_MODEL_ONLY = True
MONITOR_METRIC = 'val_loss'

# ==================== EVALUATION METRICS ====================
# Metrics to track during training
METRICS = ['accuracy', 'precision', 'recall', 'auc']

# Confidence threshold for predictions
PREDICTION_THRESHOLD = 0.5

# ==================== CLASS LABELS ====================
CLASS_LABELS = {
    0: 'Non-Dyslexic',
    1: 'Dyslexic'
}

CLASS_NAMES = list(CLASS_LABELS.values())
NUM_CLASSES = len(CLASS_LABELS)

# ==================== LOGGING ====================
# Logging configuration
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_FILE = os.path.join(LOGS_DIR, 'dyslexia_detection.log')

# ==================== INFERENCE ====================
# Confidence threshold for predictions in inference
INFERENCE_CONFIDENCE_THRESHOLD = 0.5

# Maximum image size for upload (in MB)
MAX_UPLOAD_SIZE_MB = 10

# Supported image formats
ALLOWED_IMAGE_FORMATS = {'jpg', 'jpeg', 'png', 'bmp', 'tiff'}

# ==================== DEPLOYMENT ====================
# For production deployment settings
DEPLOYMENT_ENV = 'development'  # 'development', 'staging', 'production'
USE_GPU = True                  # Enable GPU acceleration if available

# ==================== DATA GENERATION (FOR TESTING) ====================
# Number of synthetic samples to generate for testing
NUM_SYNTHETIC_DYSLEXIC_SAMPLES = 200
NUM_SYNTHETIC_NON_DYSLEXIC_SAMPLES = 200
