"""
Synthetic Data Generator for Testing
=====================================

This script generates synthetic handwriting images for testing the model
without needing real handwriting datasets.

Features:
- Generates random handwriting patterns
- Creates both dyslexic and non-dyslexic samples
- Saves images in structured directories
- Supports batch generation

Author: ML Team
Date: 2024
"""

import os
import numpy as np
import cv2
from pathlib import Path
import random
from typing import Tuple
import logging

# Setup paths
import sys
sys.path.insert(0, os.path.dirname(__file__) + '/src')

from .config import (
    DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
    IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS,
    NUM_SYNTHETIC_DYSLEXIC_SAMPLES, NUM_SYNTHETIC_NON_DYSLEXIC_SAMPLES,
    LOGS_DIR
)

# Setup logging
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, 'data_generation.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SyntheticHandwritingGenerator:
    """
    Generate synthetic handwriting images for testing.
    
    Creates images with different characteristics:
    - Non-dyslexic: Regular, consistent letter patterns
    - Dyslexic: Irregular spacing, varying sizes, inconsistent strokes
    """
    
    def __init__(self, image_height=IMAGE_HEIGHT, image_width=IMAGE_WIDTH):
        """
        Initialize the handwriting generator.
        
        Args:
            image_height (int): Height of generated images
            image_width (int): Width of generated images
        """
        self.image_height = image_height
        self.image_width = image_width
        logger.info(f"SyntheticHandwritingGenerator initialized with "
                   f"dimensions: {image_height}x{image_width}")
    
    def generate_non_dyslexic_sample(self) -> np.ndarray:
        """
        Generate a synthetic non-dyslexic handwriting sample.
        
        Characteristics:
        - Regular letter spacing
        - Consistent letter size
        - Straight baseline
        - Uniform stroke thickness
        - Clear, readable text appearance
        
        Returns:
            np.ndarray: Generated image (RGB)
        """
        # Create white background
        image = np.ones((self.image_height, self.image_width, 3), 
                       dtype=np.uint8) * 255
        
        # Add some texture to make it more realistic
        noise = np.random.randint(240, 256, 
                                 (self.image_height, self.image_width, 3),
                                 dtype=np.uint8)
        image = cv2.addWeighted(image, 0.7, noise, 0.3, 0)
        
        # Draw regular, consistent letters
        y_start = 50
        x_start = 30
        line_height = 60
        char_width = 40
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        thickness = 2
        color = (0, 0, 0)  # Black text
        
        # Write text with consistent spacing
        text_lines = [
            "The quick brown",
            "fox jumps over",
            "the lazy dog"
        ]
        
        for line_idx, text in enumerate(text_lines):
            y = y_start + line_idx * line_height
            cv2.putText(image, text, (x_start, y), font, 
                       font_scale, color, thickness)
        
        # Add slight blur for smoothness
        image = cv2.GaussianBlur(image, (3, 3), 0)
        
        return image
    
    def generate_dyslexic_sample(self) -> np.ndarray:
        """
        Generate a synthetic dyslexic handwriting sample.
        
        Characteristics:
        - Irregular letter spacing
        - Varying letter sizes
        - Inconsistent baseline
        - Variable stroke thickness
        - Distorted letter shapes
        
        Returns:
            np.ndarray: Generated image (RGB)
        """
        # Create white background with texture
        image = np.ones((self.image_height, self.image_width, 3), 
                       dtype=np.uint8) * 255
        
        noise = np.random.randint(230, 256, 
                                 (self.image_height, self.image_width, 3),
                                 dtype=np.uint8)
        image = cv2.addWeighted(image, 0.7, noise, 0.3, 0)
        
        # Draw irregular, inconsistent letters
        font = cv2.FONT_HERSHEY_SIMPLEX
        color = (0, 0, 0)
        
        y_start = 40
        x_pos = 30
        
        # Text with varying sizes and positions
        text = "The quick brown"
        char_height_base = 50
        
        for idx, char in enumerate(text):
            # Random variations
            y_offset = np.random.randint(-10, 15)  # Baseline variation
            size_factor = np.random.uniform(0.8, 1.3)  # Size variation
            angle = np.random.randint(-10, 10)  # Rotation
            thickness = np.random.randint(1, 4)  # Thickness variation
            
            y = y_start + y_offset + int(char_height_base * size_factor) - 10
            
            # Skip space, just move forward
            if char == ' ':
                x_pos += np.random.randint(15, 35)
                continue
            
            # Apply rotation using affine transform
            font_scale = size_factor
            
            # Draw with some distortion
            cv2.putText(image, char, (x_pos, y), font, 
                       font_scale, color, thickness)
            
            x_pos += int(30 * size_factor) + np.random.randint(-5, 10)
        
        # Add second line with more distortion
        y_pos = 130
        text2 = "fox jumps"
        for idx, char in enumerate(text2):
            y_offset = np.random.randint(-15, 20)
            size_factor = np.random.uniform(0.7, 1.4)
            thickness = np.random.randint(1, 4)
            
            if char == ' ':
                x_pos += np.random.randint(20, 40)
                continue
            
            cv2.putText(image, char, (x_pos, y_pos + y_offset), font,
                       size_factor, color, thickness)
            x_pos += int(30 * size_factor) + np.random.randint(-8, 12)
        
        # Add some noise and artifacts for realistic distortion
        if np.random.random() > 0.5:
            # Add some scratches or extra marks
            for _ in range(np.random.randint(2, 6)):
                pt1 = (np.random.randint(0, self.image_width),
                      np.random.randint(0, self.image_height))
                pt2 = (np.random.randint(0, self.image_width),
                      np.random.randint(0, self.image_height))
                cv2.line(image, pt1, pt2, (100, 100, 100), 
                        np.random.randint(1, 3))
        
        return image
    
    def generate_batch(self, num_dyslexic=100, num_non_dyslexic=100,
                      output_dir=RAW_DATA_DIR, start_index=0):
        """
        Generate a batch of synthetic training images.
        
        Args:
            num_dyslexic (int): Number of dyslexic samples to generate
            num_non_dyslexic (int): Number of non-dyslexic samples to generate
            output_dir (str): Directory to save generated images
            start_index (int): Starting index for file naming
        """
        # Create output directories
        dyslexic_dir = os.path.join(output_dir, 'dyslexic')
        non_dyslexic_dir = os.path.join(output_dir, 'non_dyslexic')
        
        os.makedirs(dyslexic_dir, exist_ok=True)
        os.makedirs(non_dyslexic_dir, exist_ok=True)
        
        logger.info(f"Generating {num_dyslexic} dyslexic samples...")
        
        # Generate dyslexic samples
        for i in range(num_dyslexic):
            image = self.generate_dyslexic_sample()
            filename = os.path.join(dyslexic_dir, f'dyslexic_{i+start_index:04d}.png')
            cv2.imwrite(filename, image)
            
            if (i + 1) % 25 == 0:
                logger.info(f"Generated {i + 1} dyslexic samples")
        
        logger.info(f"Generating {num_non_dyslexic} non-dyslexic samples...")
        
        # Generate non-dyslexic samples
        for i in range(num_non_dyslexic):
            image = self.generate_non_dyslexic_sample()
            filename = os.path.join(non_dyslexic_dir, f'non_dyslexic_{i+start_index:04d}.png')
            cv2.imwrite(filename, image)
            
            if (i + 1) % 25 == 0:
                logger.info(f"Generated {i + 1} non-dyslexic samples")
        
        logger.info(f"Batch generation complete!")
        logger.info(f"Dyslexic samples: {dyslexic_dir}")
        logger.info(f"Non-dyslexic samples: {non_dyslexic_dir}")
        
        return dyslexic_dir, non_dyslexic_dir
    
    def generate_non_dyslexic_only(self, num_non_dyslexic=100, output_dir=RAW_DATA_DIR):
        """
        Generate only non-dyslexic samples, starting from the next available index.
        
        Args:
            num_non_dyslexic (int): Number of non-dyslexic samples to generate
            output_dir (str): Directory to save generated images
        """
        non_dyslexic_dir = os.path.join(output_dir, 'non_dyslexic')
        os.makedirs(non_dyslexic_dir, exist_ok=True)
        
        # Find the next available index
        existing_files = [f for f in os.listdir(non_dyslexic_dir) if f.startswith('non_dyslexic_') and f.endswith('.png')]
        if existing_files:
            indices = []
            for f in existing_files:
                try:
                    # Extract number from filename like 'non_dyslexic_0123.png'
                    parts = f.split('_')
                    if len(parts) >= 3:
                        num_part = parts[2]  # '0123.png'
                        idx = int(num_part.split('.')[0])  # '0123'
                        indices.append(idx)
                except (ValueError, IndexError):
                    continue  # Skip files that don't match the expected pattern
            start_index = max(indices) + 1 if indices else 0
        else:
            start_index = 0
        
        logger.info(f"Generating {num_non_dyslexic} additional non-dyslexic samples starting from index {start_index}...")
        
        # Generate non-dyslexic samples
        for i in range(num_non_dyslexic):
            image = self.generate_non_dyslexic_sample()
            filename = os.path.join(non_dyslexic_dir, f'non_dyslexic_{i+start_index:04d}.png')
            cv2.imwrite(filename, image)
            
            if (i + 1) % 25 == 0:
                logger.info(f"Generated {i + 1} non-dyslexic samples")
        
        logger.info(f"Additional non-dyslexic samples generated!")
        logger.info(f"Non-dyslexic samples: {non_dyslexic_dir}")
        
        return non_dyslexic_dir


def create_sample_images():
    """
    Create a small set of sample images for testing.
    
    This is useful for quick testing without generating large datasets.
    """
    logger.info("Creating sample images for testing...")
    
    # Create sample directory
    sample_dir = os.path.join(DATA_DIR, 'samples')
    dyslexic_sample_dir = os.path.join(sample_dir, 'dyslexic')
    non_dyslexic_sample_dir = os.path.join(sample_dir, 'non_dyslexic')
    
    os.makedirs(dyslexic_sample_dir, exist_ok=True)
    os.makedirs(non_dyslexic_sample_dir, exist_ok=True)
    
    generator = SyntheticHandwritingGenerator()
    
    # Generate a few samples of each type
    for i in range(5):
        # Dyslexic sample
        dyslexic_image = generator.generate_dyslexic_sample()
        dyslexic_path = os.path.join(dyslexic_sample_dir, f'sample_{i:02d}.png')
        cv2.imwrite(dyslexic_path, dyslexic_image)
        logger.info(f"Created dyslexic sample: {dyslexic_path}")
        
        # Non-dyslexic sample
        non_dyslexic_image = generator.generate_non_dyslexic_sample()
        non_dyslexic_path = os.path.join(non_dyslexic_sample_dir, 
                                         f'sample_{i:02d}.png')
        cv2.imwrite(non_dyslexic_path, non_dyslexic_image)
        logger.info(f"Created non-dyslexic sample: {non_dyslexic_path}")
    
    print(f"\nSample images created in {sample_dir}")
    return sample_dir


def main():
    """Main function to generate synthetic data."""
    
    logger.info("="*60)
    logger.info("Starting Synthetic Data Generation")
    logger.info("="*60)
    
    # Create directory structure
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    
    # Initialize generator
    generator = SyntheticHandwritingGenerator()
    
    # Generate additional non-dyslexic samples
    print("Generating additional non-dyslexic data...")
    print(f"Additional non-dyslexic samples: 100")
    
    generator.generate_non_dyslexic_only(num_non_dyslexic=100)
    
    print("\nAdditional data generation complete!")
    print(f"Data saved to: {RAW_DATA_DIR}")


if __name__ == "__main__":
    main()
