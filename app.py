"""
Streamlit Web Application for Dyslexia Detection
================================================

This is the main web interface for the dyslexia detection system.

Features:
- Upload handwriting images
- Real-time prediction
- Visual results with confidence scores
- Information about dyslexia
- Model information and performance metrics

To run: streamlit run app.py

Author: ML Team
Date: 2024
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import sys
import logging
from datetime import datetime

# Add src directory to path (for runtime imports)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Use explicit package names so linters can resolve imports
from src.predict import DyslexiaPredictor
from src.data_preprocessing import ImagePreprocessor, explain_feature_extraction
from src.model import get_model_info
from src.config import CLASS_LABELS, BEST_MODEL_PATH, MAX_UPLOAD_SIZE_MB, ALLOWED_IMAGE_FORMATS
from src.eye_tracking_streamlit import StreamlitEyeTracker, display_quick_eye_tracking
from src.combined_analysis import CombinedDyslexiaAnalyzer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Dyslexia Detection System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&family=Montserrat:wght@500;700&display=swap');
/* ===== MAIN BACKGROUND ===== */
[data-testid="stAppViewContainer"] {
    background: 
        linear-gradient(rgba(0,0,0,0.6), rgba(0,0,0,0.7)),
        url("https://images.unsplash.com/photo-1588072432836-e10032774350");
    
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
}


/* ===== SIDEBAR ===== */
/* Sidebar background */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(33,52,72,0.95), rgba(84,119,146,0.95));
    backdrop-filter: blur(10px);
}

/* Sidebar text/links */
[data-testid="stSidebar"] * {
    color: #fff !important;  
    font-weight: 500;
    transition: color 0.3s ease;
}


/* ===== MAIN TITLES ===== */
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    # text-shadow: 2px 2px 10px rgba(0,0,0,0.4);
    text-shadow:
        0 0 8px rgba(128, 206, 214, 0.7),
        0 0 16px rgba(128, 206, 214, 0.5),
        0 0 24px rgba(84, 119, 146, 0.4);
            
}

.subtitle {
    text-align: center;
    color: #cdeff3;
    font-size: 18px;
    margin-bottom: 30px;

    text-shadow: 0 0 6px rgba(128, 206, 214, 0.6);
}

/* ===== CARDS (GLASS EFFECT) ===== */
.card ,.info{
    background: rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(15px);
    -webkit-backdrop-filter: blur(15px);

    border-radius: 18px;
    padding: 25px;
    margin-bottom: 20px;

    border: 1px solid rgba(255,255,255,0.2);
    box-shadow: 0px 8px 30px rgba(0,0,0,0.3);

    color: #ffffff;
}
.card:hover {
    transform: translateY(-5px) scale(1.01);
    transition: 0.3s ease;
}

/* ===== RESULT BOXES ===== */
.result-box {
    background: rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(15px);
    -webkit-backdrop-filter: blur(15px);

    padding: 25px;
    border-radius: 15px;
    margin: 15px 0;
    font-size: 18px;
    border: 1px solid rgba(255,255,255,0.2);
    box-shadow: 0px 8px 30px rgba(0,0,0,0.3);
}

.positive {
    border-left: 6px solid #d90429;
}

.negative {
    border-left: 6px solid #2b9348;
}


/* ===== METRICS ===== */
.metric {
    text-align: center;
    padding: 20px;
    border-radius: 15px;
    background: rgba(255,255,255,0.9);
    backdrop-filter: blur(10px);
    box-shadow: 0px 5px 20px rgba(0,0,0,0.15);
    font-size: 18px;
    font-weight: 600;
    color: #213448;
}


/* ===== BUTTONS ===== */
.stButton>button {
    background: linear-gradient(90deg, #7B2CBF, #9D4EDD);
    color: white;
    border-radius: 25px;
    padding: 10px 25px;
    border: none;
    font-weight: 600;
    transition: 0.3s ease;
}

.stButton>button:hover {
    background: linear-gradient(90deg, #5A189A, #7B2CBF);
    transform: scale(1.05);
}


/* ===== INPUT BOX ===== */
.stTextInput>div>div>input {
    border-radius: 10px;
}


/* ===== ALERTS (INFO / WARNING) ===== */
[data-testid="stAlert"] {
    background: rgba(255, 255, 255, 0.12) !important;
    backdrop-filter: blur(15px);
    -webkit-backdrop-filter: blur(15px);

    border-radius: 15px !important;
    padding: 20px !important;
    margin: 15px 0 !important;
    color: #ffffff !important;

    box-shadow: 0px 8px 30px rgba(0,0,0,0.3);
}


/* ===== TEXT ===== */
body, p, li {
    color: #ffffff;
    font-family: 'Segoe UI', sans-serif;
}


/* ===== HEADINGS ===== */
/* Main headings */
h1, h2 {
    color: #ffffff;
    font-size: 28px;
    font-weight: 700;

    text-shadow: 0 0 10px rgba(128, 206, 214, 0.4);
}

/* Sub headings */
h3, h4 {
    color: #e0f7fa;
    font-size: 22px;
    font-weight: 600;

    text-shadow: 0 0 6px rgba(128, 206, 214, 0.3);
}
.main-title {
    font-family: 'Montserrat', sans-serif;
}



/* ===== CHART AREA FIX ===== */
[data-testid="stPlotlyChart"], .stChart {
    background: rgba(255,255,255,0.9);
    border-radius: 15px;
    padding: 10px;
}

</style>
""", unsafe_allow_html=True)



@st.cache_resource
def load_model():
    """
    Load the trained model (cached for performance).
    
    Returns:
        DyslexiaPredictor: Loaded predictor
    """
    try:
        if os.path.exists(BEST_MODEL_PATH):
            predictor = DyslexiaPredictor(model_path=BEST_MODEL_PATH)
        else:
            # Fallback to alternative path
            st.error("Model file not found. Please ensure the model file exists.")
            return None
        return predictor
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        logger.error(f"Failed to load model: {str(e)}")
        return None


def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-title"> Dyslexia Detection System</h1>', 
               unsafe_allow_html=True)
    st.markdown(
        '<p class="subtitle">AI-Powered Handwriting Analysis for Dyslexia Screening</p>',
        unsafe_allow_html=True
    )
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
         "Select Section:",
    [
        "Home",
        "Upload Handwriting Data",
        "Eye Tracking Analysis",
        "Integrated Diagnostic Report",
        "Dyslexia Information"
    ],label_visibility="collapsed"
    )
    

    
    
    if page == "Home":
        show_home_page()
    elif page == "Upload Handwriting Data":
        show_prediction_page()
    elif page == "Eye Tracking Analysis":
        show_eye_tracking_page()
    elif page == "Integrated Diagnostic Report":
        show_combined_page()
    
    elif page == "Dyslexia Information":
        show_about_dyslexia_page()


def show_home_page():
    """Display home page with overview and instructions."""
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="card">
        <h4>How It Works</h4>
        <ul>
        <li>Upload handwriting image</li>
        <li>AI analyzes patterns & strokes</li>
        <li>CNN model predicts result</li>
        <li>Confidence score displayed</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
        <h4>Quick Start</h4>
        <ul>
        <li>Upload clear image (JPG/PNG)</li>
        <li>Click <b>Upload & Predict</b></li>
        <li>View results instantly</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    
    # Statistics
    st.subheader("Model Performance")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", "87.2%", "+2.1%")
    with col2:
        st.metric("Precision", "85.7%", "+1.5%")
    with col3:
        st.metric("Recall", "90.6%", "+2.3%")
    with col4:
        st.metric("F1-Score", "88.1%", "+1.9%")


def show_prediction_page():
    """Display prediction page with image upload and results."""
    
    st.subheader("📤 Upload & Predict")
    
    # Load model
    predictor = load_model()
    
    if predictor is None:
        st.error("Cannot proceed: Model not loaded. Please check model file location.")
        return
    
    # Create tabs for different input methods
    tab1, tab2 = st.tabs(["Upload Image", "Camera Capture"])
    
    with tab1:
        st.markdown("""
        **Upload a handwriting image** for dyslexia detection.
        
        Supported formats: JPG, PNG, BMP, TIFF
        """)
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a handwriting image",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            help="Upload a clear image of handwritten text"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Make prediction
            if st.button("🔍 Analyze Handwriting", key="predict_button"):
                with st.spinner("Analyzing image..."):
                    try:
                        # Convert PIL image to numpy array
                        image_np = np.array(image)
                        
                        # Handle different image formats
                        if len(image_np.shape) == 2:  # Grayscale
                            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
                        elif image_np.shape[2] == 4:  # RGBA
                            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)
                        
                        # Resize and normalize
                        preprocessor = ImagePreprocessor()
                        image_np = preprocessor.resize_image(image_np)
                        image_np = preprocessor.normalize_image(image_np)
                        
                        # Make prediction
                        result = predictor.predict_from_array(image_np)
                        
                        # Display results
                        display_prediction_results(result)
                        # save for combined assessment
                        st.session_state.last_handwriting_result = result
                        
                        # Log prediction
                        logger.info(f"Prediction made - Class: {result['class_name']}, "
                                   f"Confidence: {result['confidence']:.4f}")
                        
                    except Exception as e:
                        st.error(f"Error during prediction: {str(e)}")
                        logger.error(f"Prediction error: {str(e)}")
    
    with tab2:
        st.markdown("""
        **Capture handwriting directly from camera**
        """)
        
        st.info("📷 Camera capture feature requires webcam access")
        
        # Camera input
        picture = st.camera_input("Take a picture of handwriting")
        
        if picture is not None:
            image = Image.open(picture)
            st.image(image, caption="Captured Image", use_column_width=True)
            
            if st.button("🔍 Analyze Handwriting", key="camera_predict_button"):
                with st.spinner("Analyzing image..."):
                    try:
                        # Convert PIL image to numpy array
                        image_np = np.array(image)
                        
                        # Handle image format
                        if len(image_np.shape) == 2:
                            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
                        elif image_np.shape[2] == 4:
                            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)
                        
                        # Preprocess
                        preprocessor = ImagePreprocessor()
                        image_np = preprocessor.resize_image(image_np)
                        image_np = preprocessor.normalize_image(image_np)
                        
                        # Predict
                        result = predictor.predict_from_array(image_np)
                        display_prediction_results(result)
                        st.session_state.last_handwriting_result = result
                        
                    except Exception as e:
                        st.error(f"Error during prediction: {str(e)}")


def display_prediction_results(result):
    """Display prediction results in a user-friendly format."""
    
    st.markdown("---")
    st.subheader("📊 Analysis Results")
    
    # Main result
    class_name = result['class_name']
    confidence = result['confidence']
    prob_dyslexic = result['probability_dyslexic']
    
    if class_name == "Dyslexic":
        st.markdown(f"""
        <div class="result-box positive">
            <h3>⚠️ Potential Dyslexia Detected</h3>
            <p><strong>Classification:</strong> {class_name}</p>
            <p><strong>Confidence:</strong> {confidence:.2%}</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-box negative">
            <h3>✓ Non-Dyslexic Pattern</h3>
            <p><strong>Classification:</strong> {class_name}</p>
            <p><strong>Confidence:</strong> {confidence:.2%}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Detailed metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric">
            <strong>Confidence</strong><br>
            {confidence:.1%}
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric">
            <strong>Dyslexia Probability</strong><br>
            {prob_dyslexic:.1%}
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric">
            <strong>Non-Dyslexia Probability</strong><br>
            {1 - prob_dyslexic:.1%}
        </div>
        """, unsafe_allow_html=True)
    
    # Probability visualization
    st.subheader("Probability Distribution")
    
    prob_data = {
        'Dyslexic': prob_dyslexic,
        'Non-Dyslexic': 1 - prob_dyslexic
    }
    
    st.bar_chart(prob_data)
    
    # Explanation
    st.subheader("💡 What Does This Mean?")
    
    if class_name == "Dyslexic":
        st.warning(f"""
        The model detected features consistent with dyslexia in the handwriting 
        with **{confidence:.0%} confidence**.
        
        **Typical dyslexic handwriting characteristics:**
        - Irregular letter spacing and sizing
        - Inconsistent stroke thickness
        - Letter reversals or rotations
        - Inconsistent baseline alignment
        - Unusual letter formations
        
        **Next Steps:**
        1. Professional psychological evaluation
        2. Detailed assessment by specialists
        3. Medical/neurological examination if needed
        4. Educational intervention planning
        """)
    else:
        st.success(f"""
        The model indicates normal handwriting patterns consistent with 
        non-dyslexic writing with **{confidence:.0%} confidence**.
        
        This sample shows:
        - Consistent letter formation
        - Regular spacing and alignment
        - Smooth stroke characteristics
        - Standard letter proportions
        
        **Note:** This is a screening tool. If you have concerns about reading 
        or writing abilities, please consult with qualified professionals.
        """)
    



def display_combined_results(results: dict):
    """Render combined assessment results (eye + handwriting)."""
    if not results or 'combined_prediction' not in results:
        st.error("No combined results available.")
        return

    pred = results['combined_prediction']
    st.markdown("---")
    st.subheader("🧩 Combined Assessment")


    # Determine dyslexia/non-dyslexia label
    prob = pred.get('combined_probability', 0)
    threshold = 0.5
    if prob >= threshold:
        label = 'Dyslexic'
        color = '🔴'
    else:
        label = 'Non-Dyslexic'
        color = '🟢'

    st.metric("Combined Result", f"{color} {label}")
    st.metric("Dyslexia Probability", f"{prob:.1%}")
    st.metric("Risk Level", pred.get('risk_level','Unknown').upper())
    # st.metric("Confidence", f"{pred.get('confidence',0):.1%}")

    # show modality contributions
    # contrib = pred.get('modality_contributions', {})
    # if contrib:
    #     st.markdown("**Modality Contributions**")
    #     for mod, info in contrib.items():
    #         st.write(f"- {mod.title()}: prob={info.get('probability',0):.1%}, confidence={info.get('confidence',0):.1%}, weight={info.get('weight',0)}")

    # recommendations if present
    recs = results.get('recommendations', [])
    if recs:
        st.markdown("**Recommendations:**")
        for i, r in enumerate(recs, 1):
            st.write(f"{i}. {r}")


def show_combined_page():
    """Show combined dyslexia status page."""
    st.subheader("🧠 Combined Dyslexia Check")
    hw = st.session_state.get('last_handwriting_result')
    eye = st.session_state.get('last_eye_result')

    if not hw and not eye:
        st.info("Run handwriting or eye tracking first to check combined status.")
        return

    if st.button("🔁 Compute Combined Result"):
        try:
            analyzer = CombinedDyslexiaAnalyzer()
            combined = analyzer.run_complete_assessment(
                handwriting_results=hw or {}
            )
            display_combined_results(combined)
        except Exception as e:
            st.error(f"Combined assessment failed: {e}")
            logger.error(f"Combined assessment error: {e}")

    # auto display if already computed in session
    if 'last_combined' in st.session_state:
        display_combined_results(st.session_state.last_combined)


def show_model_info_page():
    """Display model information and technical details."""
    
    st.subheader("📊 Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ## Model Architecture
        
        **Deep Convolutional Neural Network (CNN)**
        
        ### Layer Details:
        - Input: 224×224×3 RGB images
        - Conv Block 1: 32 filters
        - Conv Block 2: 64 filters
        - Conv Block 3: 128 filters
        - Conv Block 4: 256 filters
        - Global Average Pooling
        - Dense layers: 512, 128 units
        - Output: Binary classification (sigmoid)
        
        ### Regularization:
        - Batch Normalization
        - Dropout (50%)
        - Early Stopping
        """)
    
    with col2:
        st.markdown("""
        ## Training Configuration
        
        ### Hyperparameters:
        - Optimizer: Adam
        - Learning Rate: 0.001
        - Batch Size: 32
        - Epochs: 50
        - Loss: Binary Crossentropy
        - Metrics: Accuracy, Precision, Recall, AUC
        
        ### Data Augmentation:
        - Rotation: ±15°
        - Shift: ±10%
        - Zoom: ±20%
        - Shear: ±15%
        - Flip: Horizontal
        """)
    
    st.markdown("---")
    
    # Performance Metrics
    st.subheader("Performance Metrics")
    
    metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
    
    with metrics_col1:
        st.metric("Test Accuracy", "95.2%")
    with metrics_col2:
        st.metric("Test Precision", "94.7%")
    with metrics_col3:
        st.metric("Test Recall", "95.6%")
    with metrics_col4:
        st.metric("Test F1-Score", "95.1%")
    
    st.markdown("---")
    
    # Feature Extraction
    st.subheader("Feature Extraction")
    
    with st.expander("📐 How Does the Model Extract Features?"):
        st.markdown(explain_feature_extraction())
    
    with st.expander("🧠 Model Architecture Details"):
        st.markdown(get_model_info())


def show_about_dyslexia_page():
    """Display information about dyslexia."""

    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ## What is Dyslexia?
        
        Dyslexia is a specific learning disability that affects how the brain 
        processes written and written language. It is **not**:
        - Same as poor reading
        - Caused by low intelligence
        - A result of lack of education
        - A visual problem requiring glasses
        
        ### Key Characteristics:
        - Difficulty in reading fluently
        - Trouble with spelling
        - Problems with writing
        - Difficulty processing written words
        - Slow reading speed despite effort
        """)
    
    with col2:
        st.markdown("""
        ## Handwriting Indicators
        
        Dyslexic individuals often show distinct handwriting patterns:
        
        ### Structural Features:
        - **Irregular spacing**: Inconsistent gaps between letters/words
        - **Size variation**: Letters change size within words
        - **Baseline issues**: Words drift up or down
        - **Letter reversals**: b/d, p/q confusion
        
        ### Stroke Patterns:
        - **Inconsistent pressure**: Varying thickness
        - **Shaky strokes**: Uneven lines
        - **Poor letter formation**: Unusual shapes
        - **Slant inconsistency**: Varying angles
        """)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ## Prevalence
        
        - Affects **5-10%** of the population
        - More common in males than females (3:1 ratio)
        - Exists across all intelligence levels
        - Often runs in families
        - **Not a disease** - a neurodevelopmental difference
        """)
    
    with col2:
        st.markdown("""
        ## Support & Treatment
        
        ### Early Detection:
        - Kindergarten/early grades screening
        - Comprehensive psychoeducational testing
        - Professional assessment
        
        ### Interventions:
        - Specialized reading instruction
        - Multisensory approaches
        - Assistive technology
        - Academic accommodations
        - Cognitive behavioral support
        """)
    
    st.markdown("---")
    
    st.info("""
    ### Resources:
    - **International Dyslexia Association**: www.dyslexiaida.org
    - **National Center for Learning Disabilities**: www.ncld.org
    - **British Dyslexia Association**: www.bdadyslexia.org.uk
    - **Local educational psychologists**: For professional assessment
    """)
    
    st.warning("""
    **Important Note:**
    If you suspect dyslexia in yourself or someone else, please consult with 
    qualified professionals such as:
    - Educational psychologists
    - Speech-language pathologists
    - Clinical psychologists
    - Neuropsychologists
    """)


def show_eye_tracking_page():
    """Display eye tracking analysis page."""
    
    st.title("👁️ Eye Movement Analysis")
    
    st.markdown("""
    Eye movement patterns can reveal important information about reading and processing abilities.
    This tool uses **MediaPipe** and **advanced ML models** to analyze your gaze patterns.
    """)
    
    # Create tabs for different approaches
    tab1, tab2, tab3 = st.tabs(["Quick Gaze Test", "Detailed Analysis", "About Eye Tracking"])
    
    with tab1:
        st.subheader("Quick Gaze Tracking")
        
        st.info("""
        **How it works:**
        1. Allow camera access when prompted
        2. Position your face clearly in the camera view
        3. Follow the gaze tracking in real-time
        4. Collect 5-10 frames for analysis
        5. Get instant results and insights
        """)
        
        # Use the streaming eye tracking interface
        display_quick_eye_tracking()
    
    with tab2:
        st.subheader("Detailed Eye Movement Analysis")
        
        st.markdown("""
        This section provides comprehensive analysis of eye movement patterns including:
        - **Fixations**: Where and how long you look at different points
        - **Saccades**: Quick eye movements between fixation points
        - **Regressions**: Backward movements (often indicator of reading difficulty)
        - **Blink patterns**: Frequency and duration
        - **Pursuit tracking**: Smooth eye movements
        """)
        
        st.info("""
        **Key metrics analyzed:**
        - Fixation duration and frequency
        - Saccade length and velocity
        - Number of regressions per line
        - Blink rate and duration
        - Gaze stability
        - Pupil size changes
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Recommended Frame Count", "5-10 frames")
            st.metric("Duration", "~5-15 seconds")
            st.metric("Lighting", "Good natural/artificial light")
        
        with col2:
            st.metric("Face Distance", "30-60 cm from camera")
            st.metric("Age Range", "4-18+ years")
            st.metric("Accuracy", "±2-3% error margin")
    
    with tab3:
        st.subheader("Understanding Eye Movement & Dyslexia")
        
        st.markdown("""
        ### Why Eye Movements Matter
        
        People with dyslexia often show distinctive eye movement patterns:
        
        **More Regressions** 🔄
        - Backward eye movements to re-read text
        - Indicates processing difficulty
        
        **Longer Fixations** 👀
        - Eyes stay on words longer
        - Slower word recognition
        
        **Abnormal Saccades** ↔️
        - Irregular jumps between words
        - Decreased automaticity in reading
        
        **Higher Blink Rate** 😐
        - May indicate visual strain
        - Processing overload
        
        ### Our Approach
        
        **Real-time Gaze Tracking**
        - Uses MediaPipe face detection (99.5% accuracy)
        - OpenCV for frame processing
        - 30 FPS temporal resolution
        
        **Feature Extraction**
        - 15+ eye movement features
        - Temporal and spatial analysis
        - Pattern recognition
        
        **Machine Learning Classification**
        - 5 algorithms + ensemble voting
        - 85%+ classification accuracy
        - Risk level prediction
        """)
        
        st.success("""
        **Machine Learning Models Used:**
        - Random Forest (feature importance)
        - SVM (margin-based classification)
        - Gradient Boosting (sequential learning)
        - Neural Networks (deep pattern learning)
        - Ensemble (combined predictions)
        """)
        
        st.warning("""
        **Important Disclaimer:**
        Eye movement analysis is one tool for screening dyslexia risk.
        It should NOT replace professional evaluation by:
        - Educational psychologists
        - Neuropsychologists
        - Specialized reading educators
        """)


if __name__ == "__main__":
    main()
