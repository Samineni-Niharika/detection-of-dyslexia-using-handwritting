"""
Streamlit-Compatible Eye Movement Analysis
==========================================

Simplified eye tracking for Streamlit web interface.
Works with webcam input for real-time gaze analysis.

Author: ML Team
Date: 2026
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time
from typing import Dict, List, Optional, Tuple
import os

from .eye_tracking import EyeTracker
from .gaze_analysis import GazeAnalyzer
from .eye_ml_model import EyeMovementClassifier, EyeMovementEnsemble
from .config import MODEL_DIR


class StreamlitEyeTracker:
    """Streamlit-compatible eye tracking interface."""
    
    def __init__(self):
        """Initialize the Streamlit eye tracker."""
        self.eye_tracker = EyeTracker()
        self.gaze_analyzer = GazeAnalyzer(1280, 720)
        # By default we use an ensemble model for best accuracy
        self.classifier = EyeMovementEnsemble()
        # try to load a pre-trained model if one exists
        model_file = os.path.join(MODEL_DIR, 'eye_movement_ensemble.pkl')
        if os.path.exists(model_file):
            try:
                # individual models are pickled in EyeMovementEnsemble? if not, skip
                self.classifier = EyeMovementEnsemble()  # recreate
                # load each submodel manually if supported
                # eye_ml_model does not currently have load for ensemble, so we'll at least
                # inform user that a saved model exists
                # this placeholder can be expanded if ensemble persistence is added later
                st.info(f"Found pre-trained model at {model_file}, consider loading it manually.")
            except Exception as e:
                st.warning(f"Could not load saved ensemble model: {e}")
        self.gaze_data = []
        self.frame_count = 0
        
    def test_webcam(self) -> bool:
        """Test if webcam is available."""
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                return False
            cap.release()
            return True
        except:
            return False
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        Process a single frame for eye tracking.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            Dict with gaze information
        """
        try:
            # Ensure frame is in correct format
            if len(frame.shape) == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
            
            # Convert BGR to RGB for MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect landmarks
            success, landmark_data = self.eye_tracker.detect_face_landmarks(frame_rgb)
            
            if not success:
                return {
                    'success': False,
                    'gaze_x': 0.5,
                    'gaze_y': 0.5,
                    'blink': False
                }
            
            # Estimate gaze
            gaze_info = self.eye_tracker.estimate_gaze_direction(
                landmark_data['landmarks'],
                landmark_data['frame_shape']
            )
            
            # Normalize coordinates
            gaze_x = max(0, min(1, gaze_info.get('normalized_x', 0.5)))
            gaze_y = max(0, min(1, gaze_info.get('normalized_y', 0.5)))
            
            # Record gaze
            self.gaze_data.append([gaze_x, gaze_y, time.time()])
            self.frame_count += 1
            
            return {
                'success': True,
                'gaze_x': gaze_x,
                'gaze_y': gaze_y,
                'blink': gaze_info.get('blink', False),
                'landmarks': landmark_data
            }
            
        except Exception as e:
            st.warning(f"Error processing frame: {str(e)}")
            return {
                'success': False,
                'gaze_x': 0.5,
                'gaze_y': 0.5,
                'blink': False
            }
    
    def analyze_gaze(self) -> Dict:
        """
        Analyze collected gaze data.
        
        Returns:
            Dict with analysis results
        """
        if not self.gaze_data or len(self.gaze_data) < 5:
            return {
                'error': 'Insufficient gaze data collected',
                'frames': len(self.gaze_data)
            }
        
        try:
            # Convert to array
            gaze_array = np.array(self.gaze_data)
            
            # Extract features
            features = self.gaze_analyzer.analyze_gaze_data(gaze_array, {})
            
            if features is None or (isinstance(features, dict) and len(features) == 0):
                return {'error': 'Could not extract features'}

            # if the classifier has not been trained yet, train on synthetic data
            if not getattr(self.classifier, 'is_trained', False):
                st.info("Training internal model using synthetic data before prediction...")
                # determine number of features
                feature_count = len(features)
                # choose a generator depending on classifier type
                if isinstance(self.classifier, EyeMovementEnsemble):
                    # use first submodel to create synthetic data
                    base_model = next(iter(self.classifier.models.values()))
                    X_syn, y_syn = base_model.generate_synthetic_training_data(
                        n_samples=500, n_features=feature_count
                    )
                    self.classifier.train(X_syn, y_syn, feature_names=list(features.keys()))
                else:
                    X_syn, y_syn = self.classifier.generate_synthetic_training_data(
                        n_samples=500, n_features=feature_count
                    )
                    self.classifier.train(X_syn, y_syn, feature_names=list(features.keys()))

            # Make prediction
            prediction = None
            if isinstance(self.classifier, EyeMovementEnsemble):
                # ensemble provides predict() which returns multi-sample results
                results = self.classifier.predict(np.array([list(features.values())]))
                prediction = {
                    'dyslexic_prediction': bool(results['predictions'][0]),
                    'dyslexia_probability': float(results['probabilities'][0]),
                    'risk_level': results['risk_levels'][0],
                    'confidence': float(results['confidence_scores'][0])
                }
            else:
                prediction = self.classifier.predict_single(features)
            
            return {
                'success': True,
                'prediction': prediction,
                'features': features,
                'frame_count': len(self.gaze_data)
            }
            
        except Exception as e:
            return {'error': f'Analysis failed: {str(e)}'}
    
    def visualize_gaze_point(self, frame: np.ndarray, gaze_x: float, gaze_y: float) -> np.ndarray:
        """
        Visualize gaze point on frame.
        
        Args:
            frame: Input frame
            gaze_x: Normalized X coordinate (0-1)
            gaze_y: Normalized Y coordinate (0-1)
            
        Returns:
            Frame with gaze point drawn
        """
        h, w = frame.shape[:2]
        x = int(gaze_x * w)
        y = int(gaze_y * h)
        
        # Draw gaze point
        cv2.circle(frame, (x, y), 10, (0, 255, 0), 2)
        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
        
        # Draw crosshair
        cv2.line(frame, (x - 20, y), (x + 20, y), (0, 255, 0), 1)
        cv2.line(frame, (x, y - 20), (x, y + 20), (0, 255, 0), 1)
        
        return frame


def display_quick_eye_tracking():
    """Quick eye tracking demonstration in Streamlit."""
    
    st.subheader("👁️ Quick Gaze Tracking")
    
    # --- PATCH START: Add stimulus-based MovingDotTask option ---
    from .moving_dot_task import MovingDotTask
    tracker = StreamlitEyeTracker()

    st.markdown("**Choose Eye Tracking Mode:**")
    mode = st.radio(
        "Select mode:",
        ["Standard Gaze Tracking (Camera)", "Stimulus-Based (Moving Dot)"]
    )

    if mode == "Standard Gaze Tracking (Camera)":
        # Existing camera-based quick gaze tracking
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown("**Capture frames for analysis:**")
            if 'frames_collected' not in st.session_state:
                st.session_state.frames_collected = []
                st.session_state.tracking_active = False
            btn_col1, btn_col2, btn_col3 = st.columns(3)
            with btn_col1:
                if st.button("📷 Start Recording", key="start_eye_record"):
                    st.session_state.tracking_active = True
                    st.session_state.frames_collected = []
            with btn_col2:
                if st.button("⏹️ Stop Recording", key="stop_eye_record"):
                    st.session_state.tracking_active = False
            with btn_col3:
                if st.button("🔄 Clear Data", key="clear_eye_data"):
                    st.session_state.frames_collected = []
                    st.session_state.tracking_active = False
            camera_image = st.camera_input("Position your face in the camera", key="eye_camera")
            if camera_image is not None:
                image = Image.open(camera_image)
                frame = np.array(image)
                gaze_info = tracker.process_frame(frame)
                if gaze_info['success']:
                    frame_with_gaze = tracker.visualize_gaze_point(
                        frame.copy(), 
                        gaze_info['gaze_x'], 
                        gaze_info['gaze_y']
                    )
                    if st.session_state.tracking_active:
                        st.session_state.frames_collected.append(gaze_info)
                    st.image(frame_with_gaze, caption="Gaze Tracking Visualization", use_column_width=True)
                    st.info(f"Gaze Position: X={gaze_info['gaze_x']:.2f}, Y={gaze_info['gaze_y']:.2f}")
                else:
                    st.warning("Could not detect face. Please ensure your face is visible and well-lit.")
        with col2:
            st.markdown("**Status:**")
            if st.session_state.tracking_active:
                st.success(f"🔴 Recording\n{len(st.session_state.frames_collected)} frames")
            else:
                st.info(f"⚪ Ready\n{len(st.session_state.frames_collected)} frames")
    else:
        # Stimulus-based moving dot task
        st.info("""
        **Moving Dot Eye Tracking**
        - A blue dot will move horizontally across the screen.
        - Your gaze will be tracked in real time.
        - The system will display the dot, your gaze, and tracking error.
        - Press ESC in the pop-up window to stop.
        """)
        if st.button("▶️ Start Moving Dot Task", key="start_moving_dot_task"):
            task = MovingDotTask()
            task.run()
            st.success("Moving Dot Task completed. Data collected.")
            # Optionally, show summary or allow download
            data = task.get_data()
            if data:
                st.write("First 5 data points:")
                st.write(data[:5])

                st.download_button(
                    label="Download Data (CSV)",
                    data="\n".join(
                        ["timestamp,gaze_x,gaze_y,dot_x,dot_y"] +
                        [",".join(map(str, row)) for row in data]
                    ),
                    file_name="moving_dot_data.csv",
                    mime="text/csv"
                )
    # --- PATCH END ---
    
    # Only show status in camera mode (col2 is only defined there)
    
    # Analysis section
    if len(st.session_state.frames_collected) > 0:
        st.markdown("---")
        st.subheader("📊 Analysis Results")
        
        if st.button("🔍 Analyze Gaze Patterns", key="analyze_gaze_btn"):
            with st.spinner("Analyzing eye movements..."):
                # Set gaze_data for analysis
                tracker.gaze_data = [
                    [f['gaze_x'], f['gaze_y'], time.time()] 
                    for f in st.session_state.frames_collected
                ]
                
                # Analyze
                results = tracker.analyze_gaze()
                # store for combined page
                st.session_state.last_eye_result = results
                
                if 'error' in results:
                    st.error(results['error'])
                else:
                    # Display results
                    col1, col2, col3 = st.columns(3)
                    
                    prediction = results.get('prediction', {})
                    
                    with col1:
                        st.metric(
                            "Dyslexia Probability",
                            f"{prediction.get('dyslexia_probability', 0):.1%}",
                            delta=None
                        )
                    
                    with col2:
                        st.metric(
                            "Risk Level",
                            prediction.get('risk_level', 'Unknown').upper()
                        )
                    
                    with col3:
                        st.metric(
                            "Confidence",
                            f"{prediction.get('confidence', 0):.1%}"
                        )
                    
                    # Feature analysis
                    st.markdown("**Eye Movement Features:**")
                    
                    features = results.get('features', {})
                    feature_cols = st.columns(3)
                    
                    key_features = [
                        ('mean_fixation_duration_mean', 'Avg Fixation (s)'),
                        ('mean_saccade_length_mean', 'Avg Saccade (px)'),
                        ('num_regressions_mean', 'Regressions'),
                        ('blink_rate_mean', 'Blink Rate (/min)'),
                        ('pursuit_accuracy_mean', 'Pursuit Accuracy'),
                    ]
                    
                    for i, (key, label) in enumerate(key_features):
                        with feature_cols[i % 3]:
                            value = features.get(key, 0)
                            if isinstance(value, (int, float)):
                                st.metric(label, f"{value:.2f}")
                    
                    # Interpretation
                    st.markdown("---")
                    st.subheader("💡 What This Means")
                    
                    risk_level = prediction.get('risk_level', 'unknown').lower()
                    
                    if risk_level == 'high':
                        st.warning("""
                        **High dyslexia risk detected** based on eye movement patterns.
                        
                        Consider:
                        - Professional evaluation by a specialist
                        - Comprehensive psychological assessment
                        - Educational support planning
                        """)
                    elif risk_level == 'moderate':
                        st.info("""
                        **Moderate dyslexia risk** indicated by gaze patterns.
                        
                        Recommended:
                        - Monitor reading and writing development
                        - Consider targeted interventions
                        - Professional consultation if concerns persist
                        """)
                    else:
                        st.success("""
                        **Low dyslexia risk** based on eye movement analysis.
                        
                        Eye movement patterns appear typical.
                        Continue regular learning activities.
                        """)


if __name__ == "__main__":
    display_quick_eye_tracking()
