"""
Complete End-to-End Dyslexia Detection Pipeline
===============================================

This script demonstrates the complete workflow:
1. Generate synthetic data
2. Prepare and preprocess data
3. Build and train the model
4. Evaluate on test set
5. Make predictions on new images

Run this to see the full pipeline in action!

Author: ML Team
Date: 2024
"""

import os
import sys
import numpy as np
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
tf.get_logger().setLevel(logging.ERROR)

from config import (
    DATA_DIR, RAW_DATA_DIR, MODEL_PATH, LOGS_DIR,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, IMAGE_HEIGHT, IMAGE_WIDTH,
    TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT, RANDOM_SEED
)
from data_preprocessing import (
    ImagePreprocessor, DatasetSplitter, explain_feature_extraction
)
from model import DyslexiaCNNModel, get_model_info
from train import ModelTrainer
from evaluate import ModelEvaluator, interpret_metrics
from predict import DyslexiaPredictor
from generate_synthetic_data import SyntheticHandwritingGenerator

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DyslexiaDetectionPipeline:
    """
    Complete end-to-end pipeline for dyslexia detection.
    
    Orchestrates all steps from data generation to prediction.
    """
    
    def __init__(self):
        """Initialize the pipeline."""
        self.train_images = None
        self.train_labels = None
        self.val_images = None
        self.val_labels = None
        self.test_images = None
        self.test_labels = None
        self.trainer = None
        self.evaluator = None
        self.predictor = None
        
        logger.info("DyslexiaDetectionPipeline initialized")
    
    def step1_generate_synthetic_data(self):
        """Step 1: Generate synthetic training data."""
        print("\n" + "="*70)
        print("STEP 1: GENERATING SYNTHETIC DATA")
        print("="*70)
        
        os.makedirs(RAW_DATA_DIR, exist_ok=True)
        os.makedirs(LOGS_DIR, exist_ok=True)
        
        print("Generating 100 dyslexic and 100 non-dyslexic samples...")
        generator = SyntheticHandwritingGenerator()
        generator.generate_batch(
            num_dyslexic=100,
            num_non_dyslexic=100,
            output_dir=RAW_DATA_DIR
        )
        
        print(f"✓ Data generated at: {RAW_DATA_DIR}")
    
    def step2_load_and_preprocess_data(self):
        """Step 2: Load and preprocess data."""
        print("\n" + "="*70)
        print("STEP 2: LOADING AND PREPROCESSING DATA")
        print("="*70)
        
        print("Loading images from disk...")
        
        # Collect all image paths and labels
        dyslexic_dir = os.path.join(RAW_DATA_DIR, 'dyslexic')
        non_dyslexic_dir = os.path.join(RAW_DATA_DIR, 'non_dyslexic')
        
        filepaths = []
        labels = []
        
        # Dyslexic images (label = 1)
        if os.path.exists(dyslexic_dir):
            for filename in os.listdir(dyslexic_dir):
                if filename.endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    filepaths.append(os.path.join(dyslexic_dir, filename))
                    labels.append(1)
        
        # Non-dyslexic images (label = 0)
        if os.path.exists(non_dyslexic_dir):
            for filename in os.listdir(non_dyslexic_dir):
                if filename.endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    filepaths.append(os.path.join(non_dyslexic_dir, filename))
                    labels.append(0)
        
        filepaths = np.array(filepaths)
        labels = np.array(labels)

        # invert labels if the configuration indicates the folders are swapped
        from config import INVERT_LABELS
        if INVERT_LABELS:
            print("[WARNING] INVERT_LABELS is True: flipping dyslexic/non-dyslexic labels")
            labels = 1 - labels
        
        print(f"✓ Loaded {len(filepaths)} images")
        print(f"  Dyslexic: {np.sum(labels)} samples")
        print(f"  Non-dyslexic: {np.sum(labels == 0)} samples")
        
        # Split dataset
        print("\nSplitting dataset...")
        splitter = DatasetSplitter()
        (train_files, train_labels_split,
         val_files, val_labels_split,
         test_files, test_labels_split) = splitter.split_dataset(filepaths, labels)
        
        # Preprocess images
        print("Preprocessing images (this may take a moment)...")
        preprocessor = ImagePreprocessor()
        
        def load_and_preprocess_batch(file_paths):
            """Load and preprocess a batch of images."""
            images = []
            for filepath in file_paths:
                try:
                    image = preprocessor.preprocess_image(filepath)
                    images.append(image)
                except Exception as e:
                    logger.warning(f"Failed to load {filepath}: {e}")
            return np.array(images)
        
        print("  Preprocessing training set...")
        self.train_images = load_and_preprocess_batch(train_files)
        self.train_labels = train_labels_split[:len(self.train_images)]
        
        print("  Preprocessing validation set...")
        self.val_images = load_and_preprocess_batch(val_files)
        self.val_labels = val_labels_split[:len(self.val_images)]
        
        print("  Preprocessing test set...")
        self.test_images = load_and_preprocess_batch(test_files)
        self.test_labels = test_labels_split[:len(self.test_images)]
        
        print(f"✓ Data preprocessing complete")
        print(f"  Train: {self.train_images.shape}")
        print(f"  Val: {self.val_images.shape}")
        print(f"  Test: {self.test_images.shape}")
        
        # Show feature extraction explanation
        print("\nFeature Extraction Explanation:")
        print("-" * 70)
        print(explain_feature_extraction())
    
    def step3_build_model(self):
        """Step 3: Build and compile the model."""
        print("\n" + "="*70)
        print("STEP 3: BUILDING CNN MODEL")
        print("="*70)
        
        print("Creating model architecture...")
        
        self.trainer = ModelTrainer(
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            learning_rate=LEARNING_RATE
        )
        
        self.trainer.create_model()
        
        print("✓ Model built successfully")
        
        # Show model architecture
        print("\nModel Architecture:")
        print("-" * 70)
        print(get_model_info())
    
    def step4_train_model(self):
        """Step 4: Train the model."""
        print("\n" + "="*70)
        print("STEP 4: TRAINING MODEL")
        print("="*70)
        
        print(f"Training configuration:")
        print(f"  Batch Size: {BATCH_SIZE}")
        print(f"  Epochs: {EPOCHS}")
        print(f"  Learning Rate: {LEARNING_RATE}")
        print(f"  Training samples: {len(self.train_images)}")
        print(f"  Validation samples: {len(self.val_images)}")
        
        print("\nStarting training...")
        print("(This may take several minutes)")
        print("-" * 70)
        
        history = self.trainer.train(
            self.train_images, self.train_labels,
            self.val_images, self.val_labels
        )
        
        print("-" * 70)
        print("✓ Training complete")
        
        # Save model
        print("\nSaving model...")
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        self.trainer.save_model(MODEL_PATH)
        self.trainer.save_training_history()
        self.trainer.plot_training_history()
        
        print(f"✓ Model saved to: {MODEL_PATH}")
    
    def step5_evaluate_model(self):
        """Step 5: Evaluate the model."""
        print("\n" + "="*70)
        print("STEP 5: EVALUATING MODEL")
        print("="*70)
        
        print("Evaluating on test set...")
        
        self.evaluator = ModelEvaluator(self.trainer.get_model())
        results = self.evaluator.evaluate(self.test_images, self.test_labels)
        
        # Print results
        self.evaluator.print_results()
        
        # Plot visualizations
        print("\nGenerating visualizations...")
        self.evaluator.plot_confusion_matrix(self.test_images, self.test_labels)
        self.evaluator.plot_roc_curve(self.test_images, self.test_labels)
        self.evaluator.plot_metrics_comparison()
        self.evaluator.save_results()
        
        print("✓ Evaluation complete")
        print(f"  Plots saved to: {LOGS_DIR}")
        
        # Interpret metrics
        interpretation = interpret_metrics(
            results['accuracy'],
            results['precision'],
            results['recall'],
            results['f1_score']
        )
        print("\nMetric Interpretation:")
        print(interpretation)
    
    def step6_make_predictions(self):
        """Step 6: Make predictions on test samples."""
        print("\n" + "="*70)
        print("STEP 6: MAKING PREDICTIONS")
        print("="*70)
        
        # Initialize predictor
        self.predictor = DyslexiaPredictor(model_path=MODEL_PATH)
        
        # Get a few test samples
        num_samples = min(5, len(self.test_images))
        
        print(f"\nMaking predictions on {num_samples} test samples...")
        print("-" * 70)
        
        correct = 0
        for idx in range(num_samples):
            image = self.test_images[idx]
            true_label = self.test_labels[idx]
            
            # Make prediction
            result = self.predictor.predict_from_array(image)
            
            # Check if correct
            is_correct = (result['class_label'] == true_label)
            correct += is_correct
            
            status = "✓" if is_correct else "✗"
            
            print(f"\nSample {idx + 1} {status}:")
            print(f"  True Label: {'Dyslexic' if true_label == 1 else 'Non-Dyslexic'}")
            print(f"  Prediction: {result['class_name']}")
            print(f"  Confidence: {result['confidence']:.2%}")
            print(f"  Dyslexia Probability: {result['probability_dyslexic']:.2%}")
        
        print("-" * 70)
        print(f"\n✓ Prediction accuracy on sample: {correct}/{num_samples} ({100*correct/num_samples:.0f}%)")
    
    def run_complete_pipeline(self):
        """Run the complete pipeline."""
        try:
            # Step 1: Generate data
            self.step1_generate_synthetic_data()
            
            # Step 2: Load and preprocess
            self.step2_load_and_preprocess_data()
            
            # Step 3: Build model
            self.step3_build_model()
            
            # Step 4: Train
            self.step4_train_model()
            
            # Step 5: Evaluate
            self.step5_evaluate_model()
            
            # Step 6: Predict
            self.step6_make_predictions()
            
            # Summary
            print("\n" + "="*70)
            print("PIPELINE COMPLETE!")
            print("="*70)
            
            print("""
Next Steps:
-----------
1. Run the web app: streamlit run app.py
2. Upload your own handwriting images for predictions
3. Check the logs in 'logs/' directory for detailed information
4. Review the plots saved in 'logs/' for visualizations
5. Customize hyperparameters in 'src/config.py' for your needs

Important Note:
--------------
This system is for screening purposes only. Professional evaluation by
qualified specialists is required for proper dyslexia diagnosis.

Happy Learning! 🚀
            """)
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            print(f"\n❌ Error: {e}")
            raise


def main():
    """Main function."""
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║     DYSLEXIA DETECTION SYSTEM - COMPLETE END-TO-END PIPELINE       ║
║                                                                      ║
║  This script demonstrates the full workflow:                       ║
║  Data Generation → Preprocessing → Model Building →                 ║
║  Training → Evaluation → Prediction                                 ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Create and run pipeline
    pipeline = DyslexiaDetectionPipeline()
    pipeline.run_complete_pipeline()


if __name__ == "__main__":
    main()
