"""
Data Preprocessing Module
=========================

This module handles all image preprocessing operations including:
- Image loading and resizing
- Normalization
- Feature extraction (edge detection, contours, texture features)
- Data augmentation
- Train/Val/Test split

Author: ML Team
Date: 2024
"""

import cv2
import numpy as np
import os
from pathlib import Path
import logging
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pickle

# Import configuration
from .config import (
    IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS,
    TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT,
    RANDOM_SEED, AUGMENTATION_PARAMS, USE_DATA_AUGMENTATION,
    PROCESSED_DATA_DIR, TRAIN_DATA_DIR, VAL_DATA_DIR, TEST_DATA_DIR,
    LOGS_DIR
)

# Setup logging
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, 'preprocessing.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Handles image preprocessing operations for dyslexia detection.
    
    This class provides methods for:
    - Loading and validating images
    - Resizing to standard dimensions
    - Normalization
    - Feature extraction using computer vision techniques
    - Data augmentation
    """
    
    def __init__(self, image_height=IMAGE_HEIGHT, image_width=IMAGE_WIDTH, 
                 image_channels=IMAGE_CHANNELS):
        """
        Initialize the ImagePreprocessor.
        
        Args:
            image_height (int): Target image height
            image_width (int): Target image width
            image_channels (int): Number of color channels (3 for RGB)
        """
        self.image_height = image_height
        self.image_width = image_width
        self.image_channels = image_channels
        logger.info(f"ImagePreprocessor initialized with dimensions: {image_height}x{image_width}")
    
    def load_image(self, image_path, grayscale=False):
        """
        Load an image from file path.
        
        Args:
            image_path (str): Path to image file
            grayscale (bool): If True, load as grayscale, else as RGB
            
        Returns:
            np.ndarray: Loaded image
            
        Raises:
            FileNotFoundError: If image file doesn't exist
            ValueError: If image cannot be loaded
        """
        if not os.path.exists(image_path):
            logger.error(f"Image file not found: {image_path}")
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        if grayscale:
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        else:
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            # Convert BGR to RGB (OpenCV loads as BGR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if image is None:
            logger.error(f"Failed to load image: {image_path}")
            raise ValueError(f"Failed to load image: {image_path}")
        
        return image
    
    def resize_image(self, image):
        """
        Resize image to standard dimensions.
        
        Uses bilinear interpolation for quality preservation.
        
        Args:
            image (np.ndarray): Input image
            
        Returns:
            np.ndarray: Resized image
        """
        resized = cv2.resize(image, (self.image_width, self.image_height), 
                            interpolation=cv2.INTER_LINEAR)
        return resized
    
    def normalize_image(self, image):
        """
        Normalize image pixel values to [0, 1] range.
        
        Args:
            image (np.ndarray): Input image
            
        Returns:
            np.ndarray: Normalized image
        """
        normalized = image.astype(np.float32) / 255.0
        return normalized
    
    def extract_edges(self, image_gray):
        """
        Extract edge features using Canny edge detection.
        
        Edges are important for handwriting analysis as they represent
        the structure and shape of letters.
        
        Args:
            image_gray (np.ndarray): Grayscale image
            
        Returns:
            np.ndarray: Edge map
        """
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(image_gray, (5, 5), 0)
        
        # Canny edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        return edges
    
    def extract_contours(self, image_gray):
        """
        Extract contour features from image.
        
        Contours represent the boundaries of handwritten characters.
        Features extracted include number and properties of contours.
        
        Args:
            image_gray (np.ndarray): Grayscale image
            
        Returns:
            dict: Contour features
        """
        # Find contours
        contours, _ = cv2.findContours(image_gray, cv2.RETR_TREE, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        features = {
            'num_contours': len(contours),
            'avg_contour_area': np.mean([cv2.contourArea(c) for c in contours]) if contours else 0,
            'max_contour_area': max([cv2.contourArea(c) for c in contours]) if contours else 0,
        }
        
        return features
    
    def extract_texture_features(self, image_gray):
        """
        Extract texture features using Local Binary Pattern (LBP).
        
        Texture analysis helps identify irregular stroke patterns common
        in dyslexic handwriting.
        
        Args:
            image_gray (np.ndarray): Grayscale image
            
        Returns:
            np.ndarray: Flattened LBP histogram
        """
        # Apply Gaussian blur for smoothing
        blurred = cv2.GaussianBlur(image_gray, (3, 3), 0)
        
        # Compute Local Binary Pattern (simple implementation)
        # For more robust features, consider using skimage.feature.local_binary_pattern
        
        # Calculate gradient magnitude as texture feature alternative
        sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
        
        # Create histogram of gradient magnitudes
        histogram, _ = np.histogram(gradient_magnitude, bins=16, range=(0, 256))
        normalized_hist = histogram / (np.sum(histogram) + 1e-6)
        
        return normalized_hist
    
    def preprocess_image(self, image_path):
        """
        Complete preprocessing pipeline for a single image.
        
        Steps:
        1. Load image
        2. Resize to standard dimensions
        3. Normalize pixel values
        
        Args:
            image_path (str): Path to image file
            
        Returns:
            np.ndarray: Preprocessed image
        """
        # Load image
        image = self.load_image(image_path, grayscale=False)
        
        # Resize
        image = self.resize_image(image)
        
        # Normalize
        image = self.normalize_image(image)
        
        logger.debug(f"Preprocessed image: {image_path}, shape: {image.shape}")
        
        return image
    
    def extract_all_features(self, image):
        """
        Extract all features from an image for analysis.
        
        This method is useful for understanding what the model learns.
        
        Args:
            image (np.ndarray): Input image (RGB)
            
        Returns:
            dict: Dictionary containing all extracted features
        """
        # Convert to grayscale for edge/texture extraction
        if len(image.shape) == 3:
            image_gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            image_gray = image
        
        # Binarize image
        _, binary = cv2.threshold(image_gray, 127, 255, cv2.THRESH_BINARY)
        
        features = {
            'edges': self.extract_edges(image_gray),
            'contours': self.extract_contours(binary),
            'texture': self.extract_texture_features(image_gray),
        }
        
        return features


class DataAugmentationGenerator:
    """
    Handles data augmentation for training images.
    
    Augmentation is crucial for:
    - Increasing dataset diversity
    - Reducing overfitting
    - Simulating real-world variations in handwriting
    """
    
    def __init__(self, use_augmentation=USE_DATA_AUGMENTATION, 
                 augmentation_params=AUGMENTATION_PARAMS):
        """
        Initialize the DataAugmentationGenerator.
        
        Args:
            use_augmentation (bool): Enable/disable augmentation
            augmentation_params (dict): Augmentation parameters
        """
        self.use_augmentation = use_augmentation
        
        if use_augmentation:
            self.augmentation_generator = ImageDataGenerator(
                rotation_range=augmentation_params['rotation_range'],
                width_shift_range=augmentation_params['width_shift_range'],
                height_shift_range=augmentation_params['height_shift_range'],
                shear_range=augmentation_params['shear_range'],
                zoom_range=augmentation_params['zoom_range'],
                horizontal_flip=augmentation_params['horizontal_flip'],
                fill_mode=augmentation_params['fill_mode'],
                rescale=1./255  # Normalize pixel values
            )
            logger.info("Data augmentation enabled")
        else:
            self.augmentation_generator = ImageDataGenerator(rescale=1./255)
            logger.info("Data augmentation disabled")
    
    def get_train_generator(self, batch_size=32):
        """
        Get ImageDataGenerator configured for training.
        
        Args:
            batch_size (int): Batch size for training
            
        Returns:
            ImageDataGenerator: Configured generator
        """
        return self.augmentation_generator


class DatasetSplitter:
    """
    Handles splitting dataset into train, validation, and test sets.
    
    Ensures proper stratification to maintain class distribution
    across all splits.
    """
    
    def __init__(self, train_split=TRAIN_SPLIT, val_split=VAL_SPLIT, 
                 test_split=TEST_SPLIT, random_seed=RANDOM_SEED):
        """
        Initialize DatasetSplitter.
        
        Args:
            train_split (float): Proportion for training
            val_split (float): Proportion for validation
            test_split (float): Proportion for testing
            random_seed (int): Random seed for reproducibility
        """
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.random_seed = random_seed
        
        # Verify splits sum to 1.0
        assert abs(train_split + val_split + test_split - 1.0) < 1e-6, \
            "Train, val, and test splits must sum to 1.0"
        
        logger.info(f"Dataset splitter initialized: train={train_split}, "
                   f"val={val_split}, test={test_split}")
    
    def split_dataset(self, filepaths, labels):
        """
        Split dataset into train, validation, and test sets.
        
        Uses stratified split to maintain class distribution.
        
        Args:
            filepaths (list): List of file paths
            labels (list): List of corresponding labels
            
        Returns:
            tuple: (train_files, train_labels, val_files, val_labels, 
                   test_files, test_labels)
        """
        # First split: separate test set
        temp_files, test_files, temp_labels, test_labels = train_test_split(
            filepaths, labels,
            test_size=self.test_split,
            random_state=self.random_seed,
            stratify=labels
        )
        
        # Second split: separate train and val from remaining
        val_size = self.val_split / (self.train_split + self.val_split)
        train_files, val_files, train_labels, val_labels = train_test_split(
            temp_files, temp_labels,
            test_size=val_size,
            random_state=self.random_seed,
            stratify=temp_labels
        )
        
        logger.info(f"Dataset split complete:")
        logger.info(f"  Train: {len(train_files)} samples")
        logger.info(f"  Val: {len(val_files)} samples")
        logger.info(f"  Test: {len(test_files)} samples")
        
        return (train_files, train_labels, 
                val_files, val_labels, 
                test_files, test_labels)


def explain_feature_extraction():
    """
    Explain the feature extraction logic for interpretability.
    
    Returns:
        str: Detailed explanation of feature extraction
    """
    explanation = """
    FEATURE EXTRACTION LOGIC FOR DYSLEXIA DETECTION
    ================================================
    
    1. EDGE DETECTION (Canny Edges):
       - Identifies sharp transitions in pixel intensity
       - Reveals stroke structure and letter boundaries
       - Dyslexic handwriting often shows irregular edges and strokes
       
    2. CONTOUR ANALYSIS:
       - Number of contours indicates letter complexity
       - Average contour area reflects character size consistency
       - Irregular contours suggest writing difficulties
       
    3. TEXTURE ANALYSIS (Gradient Features):
       - Local gradient patterns capture pen pressure variations
       - Dyslexics often show inconsistent pressure patterns
       - Texture histogram represents the distribution of these patterns
       
    WHY THESE FEATURES FOR DYSLEXIA?
    ================================
    - Dyslexic individuals often exhibit irregular letter formation
    - Inconsistent stroke thickness and pressure
    - Difficulty with spatial organization on paper
    - Letter reversals and unusual slant patterns
    
    HOW CNN COMBINES THESE:
    ======================
    The CNN learns to:
    - Detect discriminative edge patterns unique to dyslexic writing
    - Identify spatial relationships between strokes
    - Recognize texture irregularities in pen pressure
    - Build hierarchical representations from low-level edges to high-level features
    """
    return explanation
