"""
Complete End-to-End Dyslexia Detection Pipeline
===============================================

This script demonstrates the complete workflow:
1. Generate synthetic data
2. Prepare and preprocess data
3. Build and train the model
4. Evaluate on test set
5. Make predictions on new images
6. Run eye movement analysis
7. Combined assessment

Run this to see the full pipeline in action!

Author: ML Team
Date: 2026
"""

import os
import sys
import numpy as np
import logging
from pathlib import Path

# Add src to path (runtime support)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
tf.get_logger().setLevel(logging.ERROR)

# Use explicit src package names for static analysis
from src.config import (
    DATA_DIR, RAW_DATA_DIR, MODEL_PATH, LOGS_DIR,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, IMAGE_HEIGHT, IMAGE_WIDTH,
    TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT, RANDOM_SEED
)
from src.data_preprocessing import (
    ImagePreprocessor, DatasetSplitter, explain_feature_extraction
)
from src.model import DyslexiaCNNModel, get_model_info
from src.train import ModelTrainer
from src.evaluate import ModelEvaluator, interpret_metrics
from src.predict import DyslexiaPredictor
from src.generate_synthetic_data import SyntheticHandwritingGenerator

# Import eye movement analysis modules
from src.combined_analysis import CombinedDyslexiaAnalyzer, DyslexiaAssessmentPipeline
from src.eye_interface import EyeTrackingInterface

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
        from src.config import INVERT_LABELS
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
    
    def step7_run_eye_movement_analysis(self):
        """Step 7: Run eye movement analysis."""
        print("\n" + "="*70)
        print("STEP 7: EYE MOVEMENT ANALYSIS")
        print("="*70)
        
        print("\nThis step demonstrates the eye movement analysis capability.")
        print("A child-friendly interface will open for interactive eye tracking.")
        print("\nFeatures:")
        print("  - Real-time eye tracking using webcam")
        print("  - Multiple visual tasks (object tracking, dot following, etc.)")
        print("  - Feature extraction (fixations, saccades, regressions)")
        print("  - ML-based dyslexia risk prediction")
        
        user_input = input("\nWould you like to run the eye movement analysis? (y/n): ").strip().lower()
        
        if user_input == 'y':
            print("\nStarting eye tracking interface...")
            print("Press ESC to close the interface")
            print("-" * 70)
            
            try:
                interface = EyeTrackingInterface()
                interface.run()
                print("-" * 70)
                print("✓ Eye movement analysis completed")
                
            except Exception as e:
                logger.error(f"Eye movement analysis failed: {e}")
                print(f"\n✗ Error running eye analysis: {e}")
                print("  Note: Webcam access is required for this feature")
        else:
            print("✓ Skipping eye movement analysis")
    
    def step8_run_combined_assessment(self):
        """Step 8: Run combined assessment (eye + handwriting)."""
        print("\n" + "="*70)
        print("STEP 8: COMBINED ASSESSMENT")
        print("="*70)
        
        print("\nThe combined assessment fuses eye movement and handwriting analysis")
        print("for improved dyslexia prediction accuracy.")
        print("\nCapabilities:")
        print("  - Multi-modal feature fusion")
        print("  - Weighted ensemble scoring")
        print("  - Confidence assessment")
        print("  - Personalized recommendations")
        
        user_input = input("\nWould you like to run the combined assessment? (y/n): ").strip().lower()
        
        if user_input == 'y':
            print("\nInitializing combined analyzer...")
            print("-" * 70)
            
            try:
                analyzer = CombinedDyslexiaAnalyzer()
                
                # For demo purposes, run with sample data
                print("Running combined assessment (using eye movement data)...")
                
                results = analyzer.run_complete_assessment()
                
                print("-" * 70)
                print("✓ Combined assessment completed")
                
                # Display results
                if results and 'combined_prediction' in results:
                    prediction = results['combined_prediction']
                    print("\nResults Summary:")
                    print(f"  Risk Level: {prediction.get('risk_level', 'Unknown').upper()}")
                    print(f"  Dyslexia Probability: {prediction.get('combined_probability', 0):.1%}")
                    print(f"  Confidence: {prediction.get('confidence', 0):.1%}")
                    
                    print("\nRecommendations:")
                    for i, rec in enumerate(results.get('recommendations', []), 1):
                        print(f"  {i}. {rec}")
                
            except Exception as e:
                logger.error(f"Combined assessment failed: {e}")
                print(f"\n✗ Error running combined assessment: {e}")
        else:
            print("✓ Skipping combined assessment")
    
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
            
            # Step 7: Eye movement analysis (optional)
            self.step7_run_eye_movement_analysis()
            
            # Step 8: Combined assessment (optional)
            self.step8_run_combined_assessment()
            
            # Summary
            print("\n" + "="*70)
            print("PIPELINE COMPLETE!")
            print("="*70)
            
            print("""
Next Steps:
-----------
1. Run the web app: streamlit run app.py
2. Upload your own handwriting images for predictions
3. Run eye movement analysis: python -c "from src.eye_interface import run_eye_tracking_session; run_eye_tracking_session()"
4. Run combined assessment: python -c "from src.combined_analysis import run_combined_assessment; run_combined_assessment()"
5. Check the logs in 'logs/' directory for detailed information
6. Review the plots saved in 'logs/' for visualizations
7. Customize hyperparameters in 'src/config.py' for your needs

Important Note:
--------------
This system is for screening purposes only. Professional evaluation by
qualified specialists is required for proper dyslexia diagnosis.

Features:
---------
✓ Handwriting Analysis - CNN-based dyslexia detection from handwriting samples
✓ Eye Movement Analysis - Real-time gaze tracking using webcam
✓ Combined Assessment - Multi-modal fusion for improved accuracy
✓ Child-Friendly Interface - Animated, child-safe visual tasks
✓ Comprehensive Reporting - Detailed analysis with recommendations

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
