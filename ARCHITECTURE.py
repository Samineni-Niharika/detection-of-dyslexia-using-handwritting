"""
SYSTEM ARCHITECTURE DIAGRAM

This file provides visual representations of the system architecture,
data flow, and model structure.
"""

# ============================================================================
# COMPLETE SYSTEM ARCHITECTURE
# ============================================================================

SYSTEM_ARCHITECTURE = """
╔══════════════════════════════════════════════════════════════════════════╗
║         DYSLEXIA DETECTION SYSTEM - COMPLETE ARCHITECTURE               ║
╚══════════════════════════════════════════════════════════════════════════╝

┌─────────────────────────────────────────────────────────────────────────┐
│ INPUT LAYER                                                              │
├─────────────────────────────────────────────────────────────────────────┤
│                     📷 Handwriting Images                               │
│            (JPG, PNG, BMP, TIFF)                                       │
│            224 x 224 RGB Format                                        │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ PREPROCESSING LAYER (data_preprocessing.py)                             │
├─────────────────────────────────────────────────────────────────────────┤
│  • Load Image                                                           │
│  • Resize to 224×224                                                   │
│  • Normalization (0-1)                                                 │
│  • Data Augmentation (rotation, zoom, shift)                          │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ FEATURE EXTRACTION                                                       │
├─────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐  ┌──────────────┐  ┌────────────────┐            │
│  │ Edge Detection  │  │ Contour      │  │ Texture        │            │
│  │ (Canny)         │  │ Analysis     │  │ Features (LBP) │            │
│  │                 │  │              │  │                │            │
│  │ • Stroke edges  │  │ • Count      │  │ • Pressure     │            │
│  │ • Boundaries    │  │ • Area       │  │ • Consistency  │            │
│  │ • Consistency   │  │ • Size       │  │ • Histogram    │            │
│  └─────────────────┘  └──────────────┘  └────────────────┘            │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ DEEP LEARNING MODEL (model.py)                                          │
├─────────────────────────────────────────────────────────────────────────┤
│                    INPUT: 224×224×3                                    │
│                            │                                            │
│        ┌───────────────────▼───────────────────┐                       │
│        │  CONV_BLOCK_1 (32 filters)           │                       │
│        │  • Conv2D (3×3)                      │                       │
│        │  • Batch Normalization               │                       │
│        │  • ReLU Activation                   │                       │
│        │  • MaxPool (2×2) → 112×112×32       │                       │
│        └───────────────────┬───────────────────┘                       │
│                            │                                            │
│        ┌───────────────────▼───────────────────┐                       │
│        │  CONV_BLOCK_2 (64 filters)           │                       │
│        │  • Conv2D (3×3)                      │                       │
│        │  • Batch Normalization               │                       │
│        │  • ReLU Activation                   │                       │
│        │  • MaxPool (2×2) → 56×56×64         │                       │
│        └───────────────────┬───────────────────┘                       │
│                            │                                            │
│        ┌───────────────────▼───────────────────┐                       │
│        │  CONV_BLOCK_3 (128 filters)          │                       │
│        │  • Conv2D (3×3)                      │                       │
│        │  • Batch Normalization               │                       │
│        │  • ReLU Activation                   │                       │
│        │  • MaxPool (2×2) → 28×28×128        │                       │
│        └───────────────────┬───────────────────┘                       │
│                            │                                            │
│        ┌───────────────────▼───────────────────┐                       │
│        │  CONV_BLOCK_4 (256 filters)          │                       │
│        │  • Conv2D (3×3)                      │                       │
│        │  • Batch Normalization               │                       │
│        │  • ReLU Activation                   │                       │
│        │  • MaxPool (2×2) → 14×14×256        │                       │
│        └───────────────────┬───────────────────┘                       │
│                            │                                            │
│        ┌───────────────────▼───────────────────┐                       │
│        │  Global Average Pooling               │                       │
│        │  Flatten to 256 features              │                       │
│        └───────────────────┬───────────────────┘                       │
│                            │                                            │
│        ┌───────────────────▼───────────────────┐                       │
│        │  Dense(512) → ReLU                   │                       │
│        │  BatchNorm                            │                       │
│        │  Dropout(0.5)                         │                       │
│        └───────────────────┬───────────────────┘                       │
│                            │                                            │
│        ┌───────────────────▼───────────────────┐                       │
│        │  Dense(128) → ReLU                   │                       │
│        │  BatchNorm                            │                       │
│        │  Dropout(0.5)                         │                       │
│        └───────────────────┬───────────────────┘                       │
│                            │                                            │
│        ┌───────────────────▼───────────────────┐                       │
│        │  Dense(1) → Sigmoid                  │                       │
│        │  OUTPUT: [0, 1]                       │                       │
│        └───────────────────┬───────────────────┘                       │
│                            │                                            │
└────────────────────────────┼─────────────────────────────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────┐
        │  CLASSIFICATION THRESHOLD (0.5)   │
        └────────────────────────────────────┘
                             │
                    ┌─────────┴─────────┐
                    │                   │
                 ≥ 0.5              < 0.5
                    │                   │
                    ▼                   ▼
            ┌──────────────┐    ┌──────────────┐
            │ Dyslexic     │    │Non-Dyslexic │
            │ (Label: 1)   │    │ (Label: 0)   │
            └──────────────┘    └──────────────┘
                    │                   │
                    └─────────┬─────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ OUTPUT                                                                    │
├──────────────────────────────────────────────────────────────────────────┤
│  • Classification: Dyslexic / Non-Dyslexic                             │
│  • Confidence: 0.0 - 1.0                                               │
│  • Probability Dyslexic: 0.0 - 1.0                                     │
│  • Probability Non-Dyslexic: 0.0 - 1.0                                 │
└──────────────────────────────────────────────────────────────────────────┘
"""

# ============================================================================
# DATA FLOW DIAGRAM
# ============================================================================

DATA_FLOW = """
╔══════════════════════════════════════════════════════════════════════════╗
║                         DATA FLOW PIPELINE                              ║
╚══════════════════════════════════════════════════════════════════════════╝

┌─────────────────────┐
│  Raw Images         │
│  (Handwriting)      │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────────────────────┐
│ generate_synthetic_data.py           │
│ • Create synthetic dyslexic samples  │
│ • Create synthetic non-dyslexic      │
└─────────┬───────────────────────────┘
          │
          ▼
┌─────────────────────────────────────┐
│ data/ (Raw Images)                   │
│ ├─ raw/dyslexic/                    │
│ ├─ raw/non_dyslexic/                │
└─────────┬───────────────────────────┘
          │
          ▼
┌─────────────────────────────────────┐
│ data_preprocessing.py                │
│ • Load images                        │
│ • Resize to 224×224                 │
│ • Normalize                          │
│ • Augmentation                       │
└─────────┬───────────────────────────┘
          │
          ▼
┌─────────────────────────────────────┐
│ data/processed/                      │
│ ├─ train/  (60%)                    │
│ ├─ val/    (20%)                    │
│ └─ test/   (20%)                    │
└─────────┬───────────────────────────┘
          │
          ├──────────────┬──────────────┬──────────────┐
          │              │              │              │
          ▼              ▼              ▼              ▼
      [TRAINING]  [VALIDATION]     [TESTING]   [PREDICTION]
          │              │              │              │
          ▼              ▼              ▼              ▼
      train.py   (feeds back)   evaluate.py     predict.py
          │              │              │              │
          ▼              ▼              ▼              ▼
      [LOSS]        [METRICS]       [RESULTS]      [PRED]
          │              │              │              │
          └──────────────┴──────────────┴──────────────┘
                         │
                         ▼
          models/best_dyslexia_model.h5
                  (Saved Model)
                         │
                    ┌────┴────┐
                    │          │
                    ▼          ▼
            Streamlit App   API Server
             (app.py)      (production)
"""

# ============================================================================
# TRAINING LOOP
# ============================================================================

TRAINING_LOOP = """
╔══════════════════════════════════════════════════════════════════════════╗
║                     TRAINING LOOP (train.py)                            ║
╚══════════════════════════════════════════════════════════════════════════╝

                    ┌─────────────────────┐
                    │ Initialize Model    │
                    │ Load Training Data  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────────────────┐
              ┌─────►  FOR each epoch (1 to 50):     │
              │     │                                 │
              │     │  FOR each batch of training:   │
              │     │  • Forward pass                │
              │     │  • Compute loss                │
              │     │    loss = BCE(pred, true)      │
              │     │  • Backward pass               │
              │     │    compute gradients           │
              │     │  • Update weights              │
              │     │    optimizer.step()            │
              │     │                                 │
              │     │  Validate on validation set    │
              │     │  Compare to previous best      │
              │     │                                 │
              │     │  IF val_loss improved:         │
              │     │    Save model (checkpoint)     │
              │     │    Best validation loss        │
              │     │  ELSE:                         │
              │     │    Increment patience counter  │
              │     │    IF patience > 10:           │
              │     └────────┐ STOP (Early Stop)    │
              │              │                        │
              └──────────────┘                        │
                             │                        │
                             ▼                        ▼
             ┌───────────────────────────────────────────────────┐
             │     Restore Best Model Weights                   │
             │     (from checkpoint)                            │
             └────────────────┬────────────────────────────────┘
                              │
                              ▼
             ┌───────────────────────────────────────────────────┐
             │     Save Final Model                             │
             │     Save Training History                        │
             │     Generate Plots                               │
             └────────────────┬────────────────────────────────┘
                              │
                              ▼
             ┌───────────────────────────────────────────────────┐
             │     Training Complete!                           │
             │     Ready for Evaluation                         │
             └───────────────────────────────────────────────────┘
"""

# ============================================================================
# EVALUATION METRICS
# ============================================================================

EVALUATION_METRICS = """
╔══════════════════════════════════════════════════════════════════════════╗
║               EVALUATION METRICS & INTERPRETATION                       ║
╚══════════════════════════════════════════════════════════════════════════╝

Predictions:        │ ACTUAL DYSLEXIC      │ ACTUAL NON-DYSLEXIC
────────────────────┼──────────────────────┼─────────────────────
PREDICTED DYSLEXIC  │ True Positive (TP)   │ False Positive (FP)
PREDICTED NON-DYS   │ False Negative (FN)  │ True Negative (TN)


METRICS (Test Set Performance):

┌─────────────────────────────────┐
│ Accuracy = (TP + TN) / Total    │
│ All correct predictions          │
│ How good in general?            │
└─────────────────────────────────┘

┌─────────────────────────────────┐
│ Precision = TP / (TP + FP)      │
│ Of predicted dyslexic,          │
│ how many actually were?         │
│ Avoid false alarms!             │
└─────────────────────────────────┘

┌─────────────────────────────────┐
│ Recall = TP / (TP + FN)         │
│ Of actual dyslexic,             │
│ how many did we catch?          │
│ Don't miss cases!               │
└─────────────────────────────────┘

┌─────────────────────────────────┐
│ F1 = 2(Precision × Recall)      │
│      / (Precision + Recall)     │
│ Balance of precision/recall     │
└─────────────────────────────────┘

┌─────────────────────────────────┐
│ ROC-AUC Score                   │
│ How good at all thresholds?     │
│ 0.5 = random                    │
│ 1.0 = perfect                   │
└─────────────────────────────────┘


CONFUSION MATRIX EXAMPLE:

            ┌─────────────────────────────┐
            │ PREDICTED                   │
            │ Dys    │    Non-Dys        │
        ┌───┼────────┼─────────┤
        │D  │ 95     │   5     │  = 100
        │y  │ TP     │   FN    │  (True)
        │s  ├────────┼─────────┤
ACTUAL  │   │        │         │
        │ND │  8     │   92    │  = 100
        │   │ FP     │   TN    │  (True)
        └───┴────────┴─────────┘

Accuracy  = (95 + 92) / 200 = 93.5%
Precision = 95 / (95 + 8) = 92.2%
Recall    = 95 / (95 + 5) = 95.0%
"""

# ============================================================================
# FILE DEPENDENCY DIAGRAM
# ============================================================================

FILE_DEPENDENCIES = """
╔══════════════════════════════════════════════════════════════════════════╗
║          FILE DEPENDENCIES & IMPORT STRUCTURE                           ║
╚══════════════════════════════════════════════════════════════════════════╝

                        config.py
                      (All settings)
                            │
            ┌───────────────┼───────────────┬──────────────┐
            │               │               │              │
            ▼               ▼               ▼              ▼
       data_preprocessing  model.py      train.py      predict.py
       .py                   │             │              │
            │                │             │              │
            │                └─────────────┼──────────────┘
            │                        │
            ▼                        ▼
       generate_synthetic    evaluate.py
       _data.py                 │
            │                   │
            └───────┬───────────┘
                    │
                    ▼
               main.py (Pipeline)
                    │
        ┌───────────┴───────────┐
        │                       │
        ▼                       ▼
    app.py               api_server.py
  (Streamlit)          (FastAPI)


IMPORT FLOW:

config.py
  ├── IMAGE_HEIGHT, WIDTH, CHANNELS
  ├── BATCH_SIZE, EPOCHS, LEARNING_RATE
  ├── MODEL_PATH, LOGS_DIR
  └── ... (all settings)

data_preprocessing.py
  ├── import config
  ├── ImagePreprocessor class
  ├── DataAugmentationGenerator class
  └── DatasetSplitter class

model.py
  ├── import config
  ├── DyslexiaCNNModel class
  └── create_transfer_learning_model()

train.py
  ├── import config, data_preprocessing, model
  ├── ModelTrainer class
  └── Uses: ImagePreprocessor, DyslexiaCNNModel

evaluate.py
  ├── import config
  ├── ModelEvaluator class
  └── Generates: confusion matrix, ROC, metrics

predict.py
  ├── import config, data_preprocessing
  ├── DyslexiaPredictor class
  └── predict_single_image(), predict_batch()

main.py (Complete Pipeline)
  ├── import config
  ├── import all modules (train, evaluate, predict)
  ├── DyslexiaDetectionPipeline class
  └── Orchestrates entire workflow

app.py (Streamlit Web App)
  ├── import predict
  └── Uses: DyslexiaPredictor for predictions
"""

# ============================================================================
# SYSTEM DEPLOYMENT OPTIONS
# ============================================================================

DEPLOYMENT_OPTIONS = """
╔══════════════════════════════════════════════════════════════════════════╗
║          DEPLOYMENT & EXECUTION OPTIONS                                 ║
╚══════════════════════════════════════════════════════════════════════════╝

OPTION 1: LOCAL STREAMLIT WEB APP
                    │
        ┌───────────┴───────────┐
        │                       │
    Windows              Mac/Linux
        │                       │
    venv\\Scripts         source venv/
    activate             bin/activate
        │                       │
        └───────────┬───────────┘
                    │
              pip install -r
              requirements.txt
                    │
        python src/generate_
        synthetic_data.py
                    │
         streamlit run app.py
                    │
         http://localhost:8501


OPTION 2: COMPLETE PIPELINE
                    │
         python main.py
                    │
        ┌───────────┼───────────┬──────────────┐
        │           │           │              │
        ▼           ▼           ▼              ▼
    Generate   Preprocess  Train Model    Evaluate
      Data        Data                       Results
        │           │           │              │
        └───────────┴───────────┴──────────────┘
                    │
            View Results &
            Trained Model
                    │
           models/*.h5
           logs/*


OPTION 3: DOCKER CONTAINERIZATION
                    │
        docker build -t
        dyslexia-detection .
                    │
        docker run -p 8501:8501
        dyslexia-detection
                    │
         http://localhost:8501


OPTION 4: CLOUD DEPLOYMENT
                    │
    ┌───────────────┼───────────────────┐
    │               │                   │
    ▼               ▼                   ▼
  Azure         AWS (ECS)           GCP
Container   Elastic Container    Cloud Run
Instances     Service
    │               │                   │
    └───────────────┼───────────────────┘
                    │
            Cloud Hosted Service
                    │
          Public URL (HTTPS)


OPTION 5: API SERVER (FastAPI)
                    │
         python api_server.py
                    │
    http://localhost:8000
                    │
    ┌───────────────┴───────────────┐
    │                               │
POST /predict            GET /health
    (single image)          (status)
    │                       │
    └───────────┬───────────┘
                │
        JSON Response
"""

# ============================================================================
# FEATURE EXTRACTION VISUALIZATION
# ============================================================================

FEATURE_EXTRACTION = """
╔══════════════════════════════════════════════════════════════════════════╗
║         HANDWRITING FEATURE EXTRACTION                                  ║
╚══════════════════════════════════════════════════════════════════════════╝

ORIGINAL IMAGE:                  EDGE DETECTION:
┌────────────────────┐          ┌────────────────────┐
│  The quick brown   │          │  ░░░░░ ░░░ ░░░░   │
│  fox               │    ──►   │  ░░░░░░░░ ░░░░░░  │
│                    │          │           ░░░░    │
└────────────────────┘          └────────────────────┘
                                  (Canny edges)


CONTOUR ANALYSIS:                TEXTURE FEATURES:
┌────────────────────┐          ┌────────────────────┐
│  The quick brown   │          │  ████░░████░░████  │
│  ╭─╮ ╭────╮ ╭───╮ │    ──►   │  ████░░████░░████  │
│  └─┘ └────┘ └───┘ │          │  ░░░░░░░░░░░░░░░░  │
└────────────────────┘          └────────────────────┘
  (Letter boundaries)           (Pressure/gradients)


DYSLEXIC vs NON-DYSLEXIC FEATURES:

NON-DYSLEXIC:                  DYSLEXIC:
┌──────────────────┐         ┌──────────────────┐
│  Regular spacing │         │ Irregular space  │
│  Consistent size │         │ Varying sizes    │
│  Straight base   │         │ Wavy baseline    │
│  Uniform strokes │         │ Thick/thin vary  │
│  Clean edges     │         │ Rough edges      │
│                  │         │                  │
│ Key Features:    │         │ Key Features:    │
│ ✓ Even spacing   │         │ ✗ Uneven space   │
│ ✓ Level aligned  │         │ ✗ Misaligned     │
│ ✓ Clear shapes   │         │ ✗ Distorted      │
└──────────────────┘         └──────────────────┘


CNN LEARNS THESE PATTERNS:

Input Image
    │
    ▼
┌──────────────────────────┐
│ CONV_BLOCK_1 (32 filters)│  Detects: Basic edges, lines
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│ CONV_BLOCK_2 (64 filters)│  Detects: Stroke patterns
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│ CONV_BLOCK_3 (128 filt.) │  Detects: Letter parts
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│ CONV_BLOCK_4 (256 filt.) │  Detects: Letter shapes
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│ Dense layers             │  Detects: Overall pattern
│ (512 → 128 → 1)         │  Dyslexic or Non-Dyslexic?
└──────────┬───────────────┘
           │
           ▼
        Result
"""

# ============================================================================
# PRINT ALL DIAGRAMS
# ============================================================================

if __name__ == "__main__":
    print(SYSTEM_ARCHITECTURE)
    print("\n" + "="*80 + "\n")
    print(DATA_FLOW)
    print("\n" + "="*80 + "\n")
    print(TRAINING_LOOP)
    print("\n" + "="*80 + "\n")
    print(EVALUATION_METRICS)
    print("\n" + "="*80 + "\n")
    print(FILE_DEPENDENCIES)
    print("\n" + "="*80 + "\n")
    print(DEPLOYMENT_OPTIONS)
    print("\n" + "="*80 + "\n")
    print(FEATURE_EXTRACTION)
    print("\n" + "="*80 + "\n")
    print("""
╔══════════════════════════════════════════════════════════════════════════╗
║              Architecture visualization complete!                       ║
║                                                                          ║
║  For detailed explanation, see:                                        ║
║  • README.md - Complete documentation                                 │
║  • QUICKSTART.md - Get started in 5 minutes                            │
║  • INSTRUCTIONS.md - How to use everything                            │
╚══════════════════════════════════════════════════════════════════════════╝
    """)
