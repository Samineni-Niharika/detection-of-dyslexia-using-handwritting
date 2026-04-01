"""
CNN Model Architecture for Dyslexia Detection
==============================================

This module defines the Convolutional Neural Network architecture
for binary classification (Dyslexic / Non-Dyslexic).

The model uses:
- Multiple convolutional layers for feature extraction
- Batch normalization for stable training
- Dropout for regularization
- Dense layers for classification

Author: ML Team
Date: 2024
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import logging
import os

# Import configuration
from .config import (
    IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS,
    BATCH_NORMALIZATION, DROPOUT_RATE, CONV_FILTERS,
    NUM_CLASSES, LOGS_DIR
)

# Setup logging
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, 'model.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DyslexiaCNNModel:
    """
    Convolutional Neural Network for Dyslexia Detection.
    
    Architecture:
    - Input: 224x224x3 RGB images
    - 4 convolutional blocks with BatchNorm and Dropout
    - 2 Dense layers for classification
    - Output: Binary classification (Dyslexic/Non-Dyslexic)
    """
    
    def __init__(self, input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS),
                 use_batch_norm=BATCH_NORMALIZATION,
                 dropout_rate=DROPOUT_RATE,
                 conv_filters=CONV_FILTERS):
        """
        Initialize the model builder.
        
        Args:
            input_shape (tuple): Shape of input images (height, width, channels)
            use_batch_norm (bool): Enable batch normalization
            dropout_rate (float): Dropout rate for regularization
            conv_filters (list): Number of filters in each conv block
        """
        self.input_shape = input_shape
        self.use_batch_norm = use_batch_norm
        self.dropout_rate = dropout_rate
        self.conv_filters = conv_filters
        self.model = None
        
        logger.info("DyslexiaCNNModel initialized")
        logger.info(f"Input shape: {input_shape}, Batch norm: {use_batch_norm}, "
                   f"Dropout: {dropout_rate}")
    
    def build(self):
        """
        Build the complete CNN model.
        
        Architecture:
        1. Input Layer (224x224x3)
        2. Conv Block 1: 32 filters, MaxPool
        3. Conv Block 2: 64 filters, MaxPool
        4. Conv Block 3: 128 filters, MaxPool
        5. Conv Block 4: 256 filters, MaxPool
        6. Global Average Pooling
        7. Dense Layer: 512 units with ReLU
        8. Dropout: 50%
        9. Dense Layer: 128 units with ReLU
        10. Dropout: 50%
        11. Output Layer: 1 unit with Sigmoid (binary classification)
        
        Returns:
            keras.Model: Compiled model ready for training
        """
        model = models.Sequential()
        
        # Input layer
        model.add(layers.Input(shape=self.input_shape))
        
        # Convolutional Block 1: 32 filters
        model.add(self._conv_block(filters=self.conv_filters[0], 
                                  kernel_size=3, 
                                  activation='relu',
                                  name='conv_block_1'))
        model.add(layers.MaxPooling2D(pool_size=(2, 2), name='maxpool_1'))
        
        # Convolutional Block 2: 64 filters
        model.add(self._conv_block(filters=self.conv_filters[1], 
                                  kernel_size=3, 
                                  activation='relu',
                                  name='conv_block_2'))
        model.add(layers.MaxPooling2D(pool_size=(2, 2), name='maxpool_2'))
        
        # Convolutional Block 3: 128 filters
        model.add(self._conv_block(filters=self.conv_filters[2], 
                                  kernel_size=3, 
                                  activation='relu',
                                  name='conv_block_3'))
        model.add(layers.MaxPooling2D(pool_size=(2, 2), name='maxpool_3'))
        
        # Convolutional Block 4: 256 filters
        model.add(self._conv_block(filters=self.conv_filters[3], 
                                  kernel_size=3, 
                                  activation='relu',
                                  name='conv_block_4'))
        model.add(layers.MaxPooling2D(pool_size=(2, 2), name='maxpool_4'))
        
        # Global Average Pooling to reduce spatial dimensions
        model.add(layers.GlobalAveragePooling2D(name='global_avg_pool'))
        
        # Dense layers for classification
        # First dense layer with dropout
        model.add(layers.Dense(512, activation='relu', name='dense_1'))
        if self.use_batch_norm:
            model.add(layers.BatchNormalization(name='batch_norm_1'))
        model.add(layers.Dropout(self.dropout_rate, name='dropout_1'))
        
        # Second dense layer with dropout
        model.add(layers.Dense(128, activation='relu', name='dense_2'))
        if self.use_batch_norm:
            model.add(layers.BatchNormalization(name='batch_norm_2'))
        model.add(layers.Dropout(self.dropout_rate, name='dropout_2'))
        
        # Output layer: Binary classification with sigmoid
        model.add(layers.Dense(1, activation='sigmoid', name='output'))
        
        self.model = model
        logger.info("Model architecture built successfully")
        
        return self.model
    
    def _conv_block(self, filters, kernel_size, activation, name):
        """
        Create a convolutional block.
        
        Block structure:
        - Conv2D layer
        - Batch Normalization (optional)
        - Activation function
        
        Args:
            filters (int): Number of filters
            kernel_size (int): Size of convolution kernel
            activation (str): Activation function name
            name (str): Name prefix for layers
            
        Returns:
            keras.Sequential: Sequential model with conv block layers
        """
        block = models.Sequential(name=name)
        
        # Convolutional layer with He initialization for ReLU
        block.add(layers.Conv2D(
            filters=filters,
            kernel_size=(kernel_size, kernel_size),
            padding='same',
            kernel_initializer='he_normal',
            name=f'{name}_conv'
        ))
        
        # Batch normalization
        if self.use_batch_norm:
            block.add(layers.BatchNormalization(name=f'{name}_bn'))
        
        # Activation function
        block.add(layers.Activation(activation, name=f'{name}_activation'))
        
        return block
    
    def compile_model(self, optimizer='adam', loss='binary_crossentropy', 
                     metrics=None):
        """
        Compile the model with optimizer and loss function.
        
        Args:
            optimizer (str or keras.optimizer): Optimizer to use
            loss (str): Loss function (binary_crossentropy for binary classification)
            metrics (list): Metrics to track during training
            
        Returns:
            keras.Model: Compiled model
        """
        if metrics is None:
            metrics = ['accuracy', 
                      keras.metrics.Precision(),
                      keras.metrics.Recall(),
                      keras.metrics.AUC()]
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        logger.info(f"Model compiled with optimizer={optimizer}, loss={loss}")
        
        return self.model
    
    def get_model_summary(self):
        """
        Get detailed model summary.
        
        Returns:
            str: Model summary as string
        """
        if self.model is None:
            logger.warning("Model not built yet. Call build() first.")
            return "Model not built"
        
        # Get model summary
        import io
        from contextlib import redirect_stdout
        
        f = io.StringIO()
        with redirect_stdout(f):
            self.model.summary()
        summary = f.getvalue()
        
        return summary
    
    def count_parameters(self):
        """
        Count total trainable and non-trainable parameters.
        
        Returns:
            dict: Dictionary with parameter counts
        """
        if self.model is None:
            return {"error": "Model not built"}
        
        total_params = self.model.count_params()
        trainable_params = sum(
            [tf.keras.backend.count_params(w) for w in self.model.trainable_weights]
        )
        non_trainable_params = sum(
            [tf.keras.backend.count_params(w) for w in self.model.non_trainable_weights]
        )
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'non_trainable_parameters': non_trainable_params
        }
    
    def get_model(self):
        """
        Get the built model.
        
        Returns:
            keras.Model: The CNN model
        """
        if self.model is None:
            logger.error("Model not built. Call build() first.")
            raise RuntimeError("Model not built. Call build() first.")
        
        return self.model


def create_transfer_learning_model(base_model_name='EfficientNetB0', 
                                  input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)):
    """
    Alternative function to create a transfer learning model.
    
    Uses pre-trained models like EfficientNet or MobileNet for better performance.
    Useful for production deployments when training resources are limited.
    
    Args:
        base_model_name (str): Name of base model ('EfficientNetB0', 'MobileNetV2', 'ResNet50')
        input_shape (tuple): Input image shape
        
    Returns:
        keras.Model: Transfer learning model
    """
    
    # Load pre-trained base model
    if base_model_name == 'EfficientNetB0':
        base_model = tf.keras.applications.EfficientNetB0(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet'
        )
    elif base_model_name == 'MobileNetV2':
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet'
        )
    elif base_model_name == 'ResNet50':
        base_model = tf.keras.applications.ResNet50(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet'
        )
    else:
        raise ValueError(f"Unknown base model: {base_model_name}")
    
    # Freeze base model weights
    base_model.trainable = False
    
    # Add custom layers
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    
    logger.info(f"Transfer learning model created using {base_model_name}")
    
    return model


# Example usage function
def get_model_info():
    """
    Print detailed information about the model architecture.
    
    Returns:
        str: Detailed model information
    """
    info = """
    DYSLEXIA DETECTION CNN MODEL
    =============================
    
    MODEL ARCHITECTURE:
    - Input: 224x224x3 RGB images
    - Conv Block 1: 32 filters → MaxPool → 112x112x32
    - Conv Block 2: 64 filters → MaxPool → 56x56x64
    - Conv Block 3: 128 filters → MaxPool → 28x28x128
    - Conv Block 4: 256 filters → MaxPool → 14x14x256
    - Global Average Pooling → 256
    - Dense(512) → BatchNorm → Dropout(0.5)
    - Dense(128) → BatchNorm → Dropout(0.5)
    - Output: Dense(1) → Sigmoid
    
    HYPERPARAMETERS:
    - Total Parameters: ~25 million (approx)
    - Trainable Parameters: ~all
    - Batch Normalization: Enabled (stabilizes training)
    - Dropout Rate: 0.5 (reduces overfitting)
    - Activation: ReLU (for hidden layers), Sigmoid (output)
    
    WHY THIS ARCHITECTURE?
    - Progressive filter increase: 32→64→128→256
      Captures features from simple edges to complex patterns
    - Batch Normalization: Speeds up convergence, allows higher learning rates
    - Dropout: Prevents co-adaptation of neurons, improves generalization
    - Global Average Pooling: Reduces parameters, more robust to spatial translations
    - Binary Classification Output: Sigmoid activation for probability [0, 1]
    
    TRAINING:
    - Loss: Binary Crossentropy
    - Optimizer: Adam (adaptive learning rate)
    - Metrics: Accuracy, Precision, Recall, AUC
    """
    return info
