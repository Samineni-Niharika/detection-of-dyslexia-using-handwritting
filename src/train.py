"""
Training Script for Dyslexia Detection Model
=============================================

This script handles the complete training pipeline:
- Data loading and preprocessing
- Model creation and compilation
- Training with validation
- Model checkpoint saving
- Training history visualization and logging

Author: ML Team
Date: 2024
"""

import os
import numpy as np
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import json
from datetime import datetime

# ML imports
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau,
    TensorBoard
)

# Local imports
from .config import (
    MODEL_PATH, BEST_MODEL_PATH, LOGS_DIR,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OPTIMIZER, LOSS_FUNCTION,
    EARLY_STOPPING_PATIENCE, EARLY_STOPPING_MIN_DELTA,
    SAVE_BEST_MODEL_ONLY, MONITOR_METRIC, METRICS,
    IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS,
    RANDOM_SEED, USE_DATA_AUGMENTATION
)
from .data_preprocessing import ImagePreprocessor, DataAugmentationGenerator
from .model import DyslexiaCNNModel

# Setup logging
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, 'training.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Handles model training and evaluation.
    
    Responsibilities:
    - Load and prepare training data
    - Create and compile model
    - Set up callbacks for training
    - Execute training loop
    - Save best model and training history
    """
    
    def __init__(self, batch_size=BATCH_SIZE, epochs=EPOCHS, 
                 learning_rate=LEARNING_RATE, optimizer=OPTIMIZER,
                 loss_function=LOSS_FUNCTION):
        """
        Initialize the ModelTrainer.
        
        Args:
            batch_size (int): Batch size for training
            epochs (int): Number of epochs to train
            learning_rate (float): Learning rate for optimizer
            optimizer (str): Optimizer name
            loss_function (str): Loss function name
        """
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        self.loss_function = loss_function
        
        self.model = None
        self.history = None
        self.training_start_time = None
        
        logger.info(f"ModelTrainer initialized: batch_size={batch_size}, "
                   f"epochs={epochs}, lr={learning_rate}")
    
    def create_model(self):
        """
        Create and compile the CNN model.
        
        Returns:
            keras.Model: Compiled model ready for training
        """
        logger.info("Creating CNN model...")
        
        # Create model
        model_builder = DyslexiaCNNModel()
        model = model_builder.build()
        
        # Get optimizer
        if self.optimizer.lower() == 'adam':
            optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
        elif self.optimizer.lower() == 'sgd':
            optimizer = tf.keras.optimizers.SGD(learning_rate=self.learning_rate)
        elif self.optimizer.lower() == 'rmsprop':
            optimizer = tf.keras.optimizers.RMSprop(learning_rate=self.learning_rate)
        else:
            optimizer = self.optimizer
        
        # Compile model
        model.compile(
            optimizer=optimizer,
            loss=self.loss_function,
            metrics=METRICS
        )
        
        self.model = model
        
        # Print model summary
        logger.info("Model architecture:")
        model.summary(print_fn=logger.info)
        
        return model
    
    def get_callbacks(self):
        """
        Create callbacks for training.
        
        Callbacks include:
        - Early stopping to prevent overfitting
        - Model checkpoint to save best model
        - Reduce learning rate on plateau
        - TensorBoard for visualization
        
        Returns:
            list: List of callbacks
        """
        callbacks = []
        
        # Early stopping callback
        early_stopping = EarlyStopping(
            monitor=MONITOR_METRIC,
            patience=EARLY_STOPPING_PATIENCE,
            min_delta=EARLY_STOPPING_MIN_DELTA,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        logger.info(f"Early stopping: monitor={MONITOR_METRIC}, "
                   f"patience={EARLY_STOPPING_PATIENCE}")
        
        # Model checkpoint callback
        model_checkpoint = ModelCheckpoint(
            filepath=BEST_MODEL_PATH,
            monitor=MONITOR_METRIC,
            save_best_only=SAVE_BEST_MODEL_ONLY,
            save_weights_only=False,
            verbose=1
        )
        callbacks.append(model_checkpoint)
        logger.info(f"Model checkpoint: saving to {BEST_MODEL_PATH}")
        
        # Reduce learning rate on plateau
        reduce_lr = ReduceLROnPlateau(
            monitor=MONITOR_METRIC,
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr)
        logger.info("ReduceLROnPlateau callback enabled")
        
        # TensorBoard callback for visualization
        tensorboard_dir = os.path.join(LOGS_DIR, 'tensorboard',
                                      datetime.now().strftime('%Y%m%d_%H%M%S'))
        tensorboard = TensorBoard(
            log_dir=tensorboard_dir,
            histogram_freq=1,
            write_graph=True,
            update_freq='epoch'
        )
        callbacks.append(tensorboard)
        logger.info(f"TensorBoard logs: {tensorboard_dir}")
        
        return callbacks
    
    def prepare_training_data(self, train_images, train_labels, 
                             val_images, val_labels):
        """
        Prepare training and validation data with augmentation.
        
        Args:
            train_images (np.ndarray): Training images
            train_labels (np.ndarray): Training labels
            val_images (np.ndarray): Validation images
            val_labels (np.ndarray): Validation labels
            
        Returns:
            tuple: Prepared (train_images, train_labels, val_images, val_labels)
        """
        logger.info(f"Training data shape: {train_images.shape}, labels shape: {train_labels.shape}")
        logger.info(f"Validation data shape: {val_images.shape}, labels shape: {val_labels.shape}")
        
        # Ensure labels are in correct format for binary classification
        train_labels = train_labels.reshape(-1, 1)
        val_labels = val_labels.reshape(-1, 1)
        
        return train_images, train_labels, val_images, val_labels
    
    def train(self, train_images, train_labels, val_images, val_labels):
        """
        Train the model.
        
        Args:
            train_images (np.ndarray): Training images
            train_labels (np.ndarray): Training labels
            val_images (np.ndarray): Validation images
            val_labels (np.ndarray): Validation labels
            
        Returns:
            dict: Training history
        """
        # Prepare data
        train_images, train_labels, val_images, val_labels = self.prepare_training_data(
            train_images, train_labels, val_images, val_labels
        )
        
        # Create model if not already created
        if self.model is None:
            self.create_model()
        
        # Get callbacks
        callbacks = self.get_callbacks()
        
        # Record start time
        self.training_start_time = datetime.now()
        logger.info(f"Training started at {self.training_start_time}")
        
        # Train model
        logger.info(f"Starting training for {self.epochs} epochs with batch size {self.batch_size}")
        
        self.history = self.model.fit(
            train_images, train_labels,
            batch_size=self.batch_size,
            epochs=self.epochs,
            validation_data=(val_images, val_labels),
            callbacks=callbacks,
            verbose=1
        )
        
        # Record end time
        training_end_time = datetime.now()
        training_duration = training_end_time - self.training_start_time
        logger.info(f"Training completed at {training_end_time}")
        logger.info(f"Total training time: {training_duration}")
        
        return self.history
    
    def save_model(self, filepath=MODEL_PATH):
        """
        Save trained model to disk.
        
        Args:
            filepath (str): Path to save model
        """
        if self.model is None:
            logger.error("No model to save. Train model first.")
            return
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
    
    def save_training_history(self, filepath=None):
        """
        Save training history to JSON file.
        
        Args:
            filepath (str): Path to save history. If None, uses default path.
        """
        if self.history is None:
            logger.warning("No training history to save.")
            return
        
        if filepath is None:
            filepath = os.path.join(LOGS_DIR, 'training_history.json')
        
        # Convert history to dict
        history_dict = {key: [float(v) for v in values] 
                       for key, values in self.history.history.items()}
        
        # Add metadata
        history_dict['metadata'] = {
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'learning_rate': self.learning_rate,
            'optimizer': self.optimizer,
            'loss_function': self.loss_function,
            'training_start_time': str(self.training_start_time),
            'augmentation_enabled': USE_DATA_AUGMENTATION
        }
        
        # Save to file
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(history_dict, f, indent=4)
        
        logger.info(f"Training history saved to {filepath}")
    
    def plot_training_history(self, save_path=None):
        """
        Plot and save training history.
        
        Creates plots for:
        - Loss (training vs validation)
        - Accuracy (training vs validation)
        - Precision and Recall
        
        Args:
            save_path (str): Directory to save plots
        """
        if self.history is None:
            logger.warning("No training history to plot.")
            return
        
        if save_path is None:
            save_path = LOGS_DIR
        
        history = self.history.history
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Training History - Dyslexia Detection Model', fontsize=16)
        
        # Plot 1: Loss
        axes[0, 0].plot(history['loss'], label='Training Loss', linewidth=2)
        axes[0, 0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0, 0].set_title('Model Loss', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Accuracy
        axes[0, 1].plot(history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[0, 1].plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[0, 1].set_title('Model Accuracy', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Precision and Recall (if available)
        if 'precision' in history and 'recall' in history:
            axes[1, 0].plot(history['precision'], label='Precision', linewidth=2)
            axes[1, 0].plot(history['recall'], label='Recall', linewidth=2)
            axes[1, 0].set_title('Precision and Recall', fontsize=12, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Score')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: AUC (if available)
        if 'auc' in history:
            axes[1, 1].plot(history['auc'], label='Training AUC', linewidth=2)
            axes[1, 1].plot(history['val_auc'], label='Validation AUC', linewidth=2)
            axes[1, 1].set_title('AUC Score', fontsize=12, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('AUC')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(save_path, 'training_history.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training history plot saved to {plot_path}")
        
        plt.close()
    
    def get_model(self):
        """Get the trained model."""
        return self.model


def main():
    """
    Main function to run training pipeline.
    
    This is a template - in practice, you would load actual data.
    For testing, generate synthetic data using generate_synthetic_data.py
    """
    logger.info("="*50)
    logger.info("Starting Dyslexia Detection Model Training")
    logger.info("="*50)
    
    # Initialize trainer
    trainer = ModelTrainer(
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        optimizer=OPTIMIZER,
        loss_function=LOSS_FUNCTION
    )
    
    # Create model
    trainer.create_model()
    
    print("To train the model, use generate_synthetic_data.py to create test data,")
    print("then load it and call trainer.train(train_images, train_labels, val_images, val_labels)")


if __name__ == "__main__":
    main()
