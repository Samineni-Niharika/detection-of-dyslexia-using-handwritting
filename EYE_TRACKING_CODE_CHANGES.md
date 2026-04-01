# Eye Tracking Integration - Code Changes Reference

## Summary of Changes

### New Files Created
1. **`src/eye_tracking_streamlit.py`** (450+ lines)
   - Streamlit-compatible wrapper for eye tracking
   - Main class: `StreamlitEyeTracker`
   - Main function: `display_quick_eye_tracking()`

### Files Modified
1. **`app.py`** (660+ lines → 780+ lines)
   - Added import for eye tracking
   - Updated sidebar navigation
   - Added new page function

---

## Detailed Code Changes

### Change 1: Import Eye Tracking Module (app.py)

**Location:** Line 36 (after existing imports)

```python
# ❌ BEFORE
from predict import DyslexiaPredictor
from data_preprocessing import ImagePreprocessor, explain_feature_extraction
from model import get_model_info
from config import CLASS_LABELS, BEST_MODEL_PATH, MAX_UPLOAD_SIZE_MB, ALLOWED_IMAGE_FORMATS

# ✅ AFTER
from predict import DyslexiaPredictor
from data_preprocessing import ImagePreprocessor, explain_feature_extraction
from model import get_model_info
from config import CLASS_LABELS, BEST_MODEL_PATH, MAX_UPLOAD_SIZE_MB, ALLOWED_IMAGE_FORMATS
from eye_tracking_streamlit import StreamlitEyeTracker, display_quick_eye_tracking
```

### Change 2: Update Sidebar Navigation (app.py)

**Location:** Around line 167 (in main() function)

```python
# ❌ BEFORE
page = st.sidebar.radio(
    "Select a page:",
    ["🏠 Home", "📤 Upload & Predict", "ℹ️ About Dyslexia"]
)

if page == "🏠 Home":
    show_home_page()
elif page == "📤 Upload & Predict":
    show_prediction_page()
# elif page == "📊 Model Info":
#     show_model_info_page()
elif page == "ℹ️ About Dyslexia":
    show_about_dyslexia_page()

# ✅ AFTER
page = st.sidebar.radio(
    "Select a page:",
    ["🏠 Home", "📤 Upload & Predict", "👁️ Eye Tracking", "ℹ️ About Dyslexia"]
)

if page == "🏠 Home":
    show_home_page()
elif page == "📤 Upload & Predict":
    show_prediction_page()
elif page == "👁️ Eye Tracking":
    show_eye_tracking_page()
# elif page == "📊 Model Info":
#     show_model_info_page()
elif page == "ℹ️ About Dyslexia":
    show_about_dyslexia_page()
```

### Change 3: Add Show Eye Tracking Page Function (app.py)

**Location:** New function added before `if __name__ == "__main__":`

```python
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
        
        # ... [rest of the function with metrics and analysis details]
    
    with tab3:
        st.subheader("Understanding Eye Movement & Dyslexia")
        # ... [educational content about eye movements and dyslexia]
```

---

## New File: eye_tracking_streamlit.py

### Key Classes and Methods

#### Class: StreamlitEyeTracker

```python
class StreamlitEyeTracker:
    """Streamlit-compatible eye tracking interface."""
    
    def __init__(self):
        """Initialize the Streamlit eye tracker."""
        # Initializes: EyeTracker, GazeAnalyzer, EyeMovementClassifier
    
    def test_webcam(self) -> bool:
        """Test if webcam is available."""
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """Process a single frame for eye tracking."""
        # Returns: success, gaze_x, gaze_y, blink status, landmarks
    
    def analyze_gaze(self) -> Dict:
        """Analyze collected gaze data."""
        # Returns: prediction, features, frame_count
    
    def visualize_gaze_point(self, frame: np.ndarray, gaze_x: float, gaze_y: float) -> np.ndarray:
        """Visualize gaze point on frame."""
        # Draws circle, crosshair at gaze location
```

#### Function: display_quick_eye_tracking()

```python
def display_quick_eye_tracking():
    """Quick eye tracking demonstration in Streamlit."""
    # Features:
    # - Webcam availability check
    # - Camera input capture
    # - Real-time gaze visualization
    # - Start/Stop/Clear controls
    # - Gaze pattern analysis
    # - Results display with metrics
    # - Risk interpretation
```

---

## Integration Points

### 1. Module Dependencies
```
eye_tracking_streamlit.py
├── imports EyeTracker (from eye_tracking.py)
├── imports GazeAnalyzer (from gaze_analysis.py)
├── imports EyeMovementClassifier (from eye_ml_model.py)
└── uses Streamlit widgets
```

### 2. Navigation Flow
```
app.py main() function
└── sidebar radio selection
    ├── "🏠 Home" → show_home_page()
    ├── "📤 Upload & Predict" → show_prediction_page()
    ├── "👁️ Eye Tracking" → show_eye_tracking_page() ← NEW
    └── "ℹ️ About Dyslexia" → show_about_dyslexia_page()
```

### 3. Eye Tracking Page Structure
```
show_eye_tracking_page()
├── Title: "👁️ Eye Movement Analysis"
├── Introduction text
└── Tab 1: Quick Gaze Test
    └── display_quick_eye_tracking()
        ├── Instructions
        ├── Camera controls (Start/Stop/Clear)
        ├── Camera input
        ├── Real-time gaze visualization
        └── Analysis and results
├── Tab 2: Detailed Analysis
    ├── Feature explanations
    ├── Recommended parameters
    └── Accuracy metrics
└── Tab 3: About Eye Tracking
    ├── Eye movement fundamentals
    ├── Dyslexia indicators
    ├── Model architecture
    └── Disclaimers
```

---

## Data Flow in Integration

```
// User Flow //
1. User opens app.py (main())
2. Sees sidebar with 4 options including "👁️ Eye Tracking"
3. Clicks "👁️ Eye Tracking"
4. show_eye_tracking_page() displays 3 tabs
5. In "Quick Gaze Test" tab:
   - display_quick_eye_tracking() called
   - StreamlitEyeTracker instance created
   - User allows camera access
   - Real-time gaze tracking starts
   - Frames collected in st.session_state.frames_collected
6. User clicks "Analyze Gaze Patterns"
   - StreamlitEyeTracker.analyze_gaze() called
   - GazeAnalyzer extracts features
   - EyeMovementClassifier makes prediction
   - Results displayed with interpretation
```

---

## File Changes Summary

| File | Type | Lines Changed | Changes |
|------|------|---------------|---------|
| app.py | Modified | +120 | Added import, navigation, show_eye_tracking_page() |
| eye_tracking_streamlit.py | New | 450+ | Complete Streamlit wrapper module |
| Total | | +570 | Integration complete |

---

## Backward Compatibility

✅ **All existing functionality preserved:**
- Home page still works
- Upload & Predict page still works (handwriting analysis)
- About Dyslexia page still works
- Model loading and caching still works
- Custom CSS styling still applied
- All navigation options functional

✅ **New functionality added:**
- Eye tracking option in sidebar
- 3-tab eye tracking interface
- Real-time gaze tracking
- Gaze pattern analysis
- Risk assessment display

---

## Testing Checklist

- [x] Imports resolve at runtime (sys.path configured)
- [x] Navigation radio button includes new option
- [x] show_eye_tracking_page() function defined
- [x] Tabs display correctly
- [x] display_quick_eye_tracking() callable
- [x] Backward compatibility maintained
- [x] No breaking changes to existing code

---

## Version Information

- **Integration Date**: 2026
- **Module Version**: 1.0
- **Streamlit Version**: 1.28+
- **Python Version**: 3.9+

---

## Quick Reference: How to Use

1. **Start the app**:
   ```bash
   streamlit run app.py
   ```

2. **In sidebar, click "👁️ Eye Tracking"**

3. **Choose a tab**:
   - Quick Gaze Test: Real-time tracking
   - Detailed Analysis: Learn about metrics
   - About Eye Tracking: Educational content

4. **In Quick Gaze Test**:
   - Allow camera when prompted
   - Position face in camera
   - Click camera icon to capture
   - Collect 5-10 frames
   - Click "Analyze Gaze Patterns"
   - View results

---

**Integration Documentation Complete!** ✅
