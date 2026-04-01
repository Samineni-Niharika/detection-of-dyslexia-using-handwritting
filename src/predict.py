"""
Prediction Module
=================

This module handles predictions on new images:
- Load trained model
- Preprocess input image
- Generate prediction with confidence score
- Provide interpretable output

Author: ML Team
Date: 2024
"""

import os
import numpy as np
import logging
import tensorflow as tf
from pathlib import Path

from .config import (
    MODEL_PATH, BEST_MODEL_PATH, LOGS_DIR,
    IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS,
    PREDICTION_THRESHOLD, CLASS_LABELS
)
from .data_preprocessing import ImagePreprocessor

# Setup logging
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, 'prediction.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DyslexiaPredictor:
    """
    Handles predictions on new handwriting images.
    
    Workflow:
    1. Load trained model
    2. Load and preprocess image
    3. Generate prediction
    4. Return result with confidence score
    """
    
    def __init__(self, model_path=BEST_MODEL_PATH, threshold=PREDICTION_THRESHOLD):
        """
        Initialize the DyslexiaPredictor.
        
        Args:
            model_path (str): Path to trained model file
            threshold (float): Classification threshold
        """
        self.model_path = model_path
        self.threshold = threshold
        self.model = None
        self.preprocessor = ImagePreprocessor(
            image_height=IMAGE_HEIGHT,
            image_width=IMAGE_WIDTH,
            image_channels=IMAGE_CHANNELS
        )
        
        # Load model
        self.load_model()
        
        logger.info(f"DyslexiaPredictor initialized with model: {model_path}, "
                   f"threshold: {threshold}")
    
    def load_model(self):
        """
        Load trained model from disk.
        
        Raises:
            FileNotFoundError: If model file doesn't exist
        """
        if not os.path.exists(self.model_path):
            logger.error(f"Model file not found: {self.model_path}")
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            logger.info(f"Model loaded successfully from {self.model_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def predict_single_image(self, image_path):
        """
        Predict dyslexia for a single image.
        
        Args:
            image_path (str): Path to image file
            
        Returns:
            dict: Prediction result with:
                  - class_name (str): 'Dyslexic' or 'Non-Dyslexic'
                  - confidence (float): Confidence score [0, 1]
                  - probability_dyslexic (float): Probability of dyslexia
                  - probability_non_dyslexic (float): Probability of non-dyslexia
        """
        if self.model is None:
            logger.error("Model not loaded")
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Preprocess image
        try:
            image = self.preprocessor.preprocess_image(image_path)
        except Exception as e:
            logger.error(f"Failed to preprocess image {image_path}: {str(e)}")
            raise
        
        # Add batch dimension
        image_batch = np.expand_dims(image, axis=0)
        
        # Make prediction
        try:
            prediction = self.model.predict(image_batch, verbose=0)[0][0]
        except Exception as e:
            logger.error(f"Prediction failed for {image_path}: {str(e)}")
            raise

        # optionally invert the raw score if configured
        from .config import INVERT_PREDICTION
        if INVERT_PREDICTION:
            logger.debug("Inverting prediction probability due to INVERT_PREDICTION flag")
            prediction = 1.0 - prediction
        
        # Determine class based on threshold
        if prediction >= self.threshold:
            class_label = 1  # Dyslexic
            class_name = CLASS_LABELS[1]
            confidence = prediction
        else:
            class_label = 0  # Non-Dyslexic
            class_name = CLASS_LABELS[0]
            confidence = 1 - prediction
        
        result = {
            'image_path': image_path,
            'class_label': class_label,
            'class_name': class_name,
            'confidence': float(confidence),
            'probability_dyslexic': float(prediction),
            'probability_non_dyslexic': float(1 - prediction),
            'threshold': self.threshold
        }
        
        logger.info(f"Prediction for {image_path}: {class_name} "
                   f"(confidence: {confidence:.4f})")
        
        return result
    
    def predict_batch(self, image_paths):
        """
        Predict dyslexia for multiple images.
        
        Args:
            image_paths (list): List of image file paths
            
        Returns:
            list: List of prediction results
        """
        results = []
        
        logger.info(f"Batch prediction for {len(image_paths)} images")
        
        for image_path in image_paths:
            try:
                result = self.predict_single_image(image_path)
                results.append(result)
            except Exception as e:
                logger.warning(f"Failed to predict for {image_path}: {str(e)}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return results
    
    def predict_from_array(self, image_array):
        """
        Predict from a numpy array (for web app usage).
        
        Args:
            image_array (np.ndarray): Image as numpy array (already preprocessed)
            
        Returns:
            dict: Prediction result
        """
        if self.model is None:
            logger.error("Model not loaded")
            raise RuntimeError("Model not loaded")
        
        # Ensure correct shape
        if len(image_array.shape) == 2:  # Grayscale
            image_array = np.stack([image_array]*3, axis=-1)
        elif len(image_array.shape) == 3 and image_array.shape[2] != 3:
            raise ValueError(f"Invalid image shape: {image_array.shape}")
        
        # Normalize if needed
        if image_array.max() > 1:
            image_array = image_array / 255.0
        
        # Add batch dimension
        image_batch = np.expand_dims(image_array, axis=0)
        
        # Predict
        prediction = self.model.predict(image_batch, verbose=0)[0][0]
        # apply inversion if requested
        from .config import INVERT_PREDICTION
        if INVERT_PREDICTION:
            logger.debug("Inverting prediction probability due to INVERT_PREDICTION flag")
            prediction = 1.0 - prediction
        
        # Determine class
        if prediction >= self.threshold:
            class_label = 1
            class_name = CLASS_LABELS[1]
            confidence = prediction
        else:
            class_label = 0
            class_name = CLASS_LABELS[0]
            confidence = 1 - prediction
        
        result = {
            'class_label': class_label,
            'class_name': class_name,
            'confidence': float(confidence),
            'probability_dyslexic': float(prediction),
            'probability_non_dyslexic': float(1 - prediction)
        }
        
        return result
    
    def get_prediction_explanation(self, result):
        """
        Generate human-readable explanation for prediction.
        
        Args:
            result (dict): Prediction result from predict_single_image()
            
        Returns:
            str: Detailed explanation
        """
        explanation = f"""
        PREDICTION RESULT
        =================
        
        Classification: {result['class_name']}
        Confidence: {result['confidence']:.2%}
        
        Probability of Dyslexia: {result['probability_dyslexic']:.2%}
        Probability of Non-Dyslexia: {result['probability_non_dyslexic']:.2%}
        Decision Threshold: {result['threshold']}
        
        INTERPRETATION:
        - The model analyzed the handwriting image for dyslexic features
        - With {result['confidence']:.2%} confidence, the sample is classified as: {result['class_name']}
        - This means the probability of dyslexia is {result['probability_dyslexic']:.2%}
        
        NOTE:
        This prediction is for screening purposes only and should not be
        considered as a medical diagnosis. Professional evaluation by
        a qualified specialist is recommended.
        """
        return explanation
    
    def set_threshold(self, threshold):
        """
        Change classification threshold.
        
        A higher threshold makes the model more conservative about predicting dyslexia.
        
        Args:
            threshold (float): New threshold value (0.0 to 1.0)
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Threshold must be between 0.0 and 1.0, got {threshold}")
        
        self.threshold = threshold
        logger.info(f"Prediction threshold changed to {threshold}")


# Example usage function
def example_prediction_workflow():
    """
    Example of how to use the DyslexiaPredictor in production.
    
    Returns:
        str: Example workflow
    """
    workflow = """
    PREDICTION WORKFLOW
    ===================
    
    # 1. Initialize predictor
    predictor = DyslexiaPredictor(model_path='models/dyslexia_cnn_model.h5')
    
    # 2. Single image prediction
    result = predictor.predict_single_image('test_image.jpg')
    print(result['class_name'])  # 'Dyslexic' or 'Non-Dyslexic'
    print(f"Confidence: {result['confidence']:.2%}")
    
    # 3. Batch prediction
    image_paths = ['img1.jpg', 'img2.jpg', 'img3.jpg']
    results = predictor.predict_batch(image_paths)
    
    # 4. Adjust threshold for more conservative predictions
    predictor.set_threshold(0.6)  # Higher threshold = fewer dyslexia predictions
    
    # 5. Get explanation
    explanation = predictor.get_prediction_explanation(result)
    print(explanation)
    """
    return workflow
