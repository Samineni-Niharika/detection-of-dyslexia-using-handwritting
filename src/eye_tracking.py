"""
Eye Tracking Module (OpenCV-based)
==================================

Simplified eye tracking using OpenCV Haar Cascades.
Compatible with all OpenCV versions.

Author: ML Team
Date: 2026
"""

import cv2
import numpy as np
import logging
import os
from typing import Tuple, Optional, Dict, List

from .config import LOGS_DIR

# Setup logging
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, 'eye_tracking.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EyeTracker:
    """
    Simple eye tracker using OpenCV Haar Cascades.
    """
    
    def __init__(self, camera_index=0, detection_confidence=0.7, tracking_confidence=0.7):
        """
        Initialize the EyeTracker.
        
        Args:
            camera_index (int): Webcam index (0 for default)
            detection_confidence (float): Confidence threshold (not used in Haar)
            tracking_confidence (float): Confidence threshold (not used in Haar)
        """
        self.camera_index = camera_index
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence
        
        # Load Haar Cascades
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
        
        self.cap = None
        self.frame_width = 0
        self.frame_height = 0
        self.fps = 0
        
        logger.info(f"EyeTracker initialized with camera index {camera_index}")
    
    def initialize_camera(self) -> bool:
        """
        Initialize and test camera connection.
        
        Returns:
            bool: True if camera initialized successfully
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            
            if not self.cap.isOpened():
                logger.error(f"Failed to open camera at index {self.camera_index}")
                return False
            
            # Try to set resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            # Get actual resolution
            self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            
            logger.info(f"Camera initialized: {self.frame_width}x{self.frame_height} @ {self.fps}fps")
            return True
        except Exception as e:
            logger.error(f"Camera initialization failed: {str(e)}")
            return False
    
    def get_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Capture a frame from webcam.
        
        Returns:
            Tuple[bool, np.ndarray]: (success, frame)
        """
        if self.cap is None:
            return False, None
        
        success, frame = self.cap.read()
        return success, frame
    
    def detect_face_landmarks(self, frame: np.ndarray) -> Tuple[bool, Optional[Dict]]:
        """
        Detect facial landmarks in a frame.
        
        Args:
            frame (np.ndarray): Input video frame
            
        Returns:
            Tuple[bool, Optional[Dict]]: (success, landmarks dict)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return False, None
        
        # Get first face
        (x, y, w, h) = faces[0]
        roi_gray = gray[y:y+h, x:x+w]
        
        # Detect eyes
        eyes = self.eye_cascade.detectMultiScale(roi_gray)
        
        h_frame, w_frame, c = frame.shape
        
        # Create landmarks at face and eye centers
        landmarks = []
        
        # Add face center
        face_center_x = x + w // 2
        face_center_y = y + h // 2
        landmarks.append((face_center_x, face_center_y, 0))
        
        # Add eye centers
        for (ex, ey, ew, eh) in eyes:
            eye_center_x = x + ex + ew // 2
            eye_center_y = y + ey + eh // 2
            landmarks.append((eye_center_x, eye_center_y, 0))
        
        return True, {
            'landmarks': landmarks,
            'face_rect': (x, y, w, h),
            'eyes': eyes,
            'frame_shape': (h_frame, w_frame, c)
        }
    
    def estimate_gaze_direction(self, landmarks: List[Tuple[int, int, float]],
                               frame_shape: Tuple[int, int, int]) -> Dict:
        """
        Estimate gaze direction from eye landmarks.
        
        Args:
            landmarks (List): Facial landmarks
            frame_shape (Tuple): Frame dimensions (h, w, c)
            
        Returns:
            Dict: Gaze information
        """
        h, w, c = frame_shape
        
        if len(landmarks) < 2:
            return {
                'left_iris': (w // 2, h // 2),
                'right_iris': (w // 2, h // 2),
                'gaze_vector': [0, 0],
                'normalized_x': 0.5,
                'normalized_y': 0.5,
                'confidence': 0.5
            }
        
        # Calculate average eye position
        eye_positions = landmarks[1:]
        avg_eye_x = np.mean([e[0] for e in eye_positions])
        avg_eye_y = np.mean([e[1] for e in eye_positions])
        
        return {
            'left_iris': (int(avg_eye_x), int(avg_eye_y)),
            'right_iris': (int(avg_eye_x), int(avg_eye_y)),
            'gaze_vector': [0, 0],
            'normalized_x': avg_eye_x / w,
            'normalized_y': avg_eye_y / h,
            'confidence': 0.7
        }
    
    def draw_gaze_visualization(self, frame: np.ndarray, gaze_info: Dict) -> np.ndarray:
        """
        Draw gaze visualization on frame.
        
        Args:
            frame (np.ndarray): Input frame
            gaze_info (Dict): Gaze information
            
        Returns:
            np.ndarray: Frame with visualization
        """
        frame_copy = frame.copy()
        
        # Draw eye circles
        cv2.circle(frame_copy, gaze_info['left_iris'], 5, (0, 255, 0), -1)
        
        # Draw crosshair at gaze point
        gaze_x, gaze_y = gaze_info['left_iris']
        cv2.line(frame_copy, (gaze_x - 15, gaze_y), (gaze_x + 15, gaze_y), (0, 255, 0), 1)
        cv2.line(frame_copy, (gaze_x, gaze_y - 15), (gaze_x, gaze_y + 15), (0, 255, 0), 1)
        
        return frame_copy
    
    def release(self):
        """Release camera resource."""
        if self.cap is not None:
            self.cap.release()
            logger.info("Camera released")
    
    def __del__(self):
        """Cleanup on deletion."""
        self.release()


class PupilDetector:
    """
    Simple pupil detection and tracking.
    """
    
    def __init__(self, smoothing_factor=0.7):
        """
        Initialize PupilDetector.
        
        Args:
            smoothing_factor (float): Smoothing factor for pupil position
        """
        self.smoothing_factor = smoothing_factor
        self.last_pupil_pos = None
        self.blink_detector = BlinkDetector()
        
    def detect_gaze_coordinates(self, landmarks: List[Tuple[int, int, float]],
                               frame_shape: Tuple[int, int, int]) -> Dict:
        """
        Get calibrated gaze coordinates on screen.
        
        Args:
            landmarks (List): Facial landmarks
            frame_shape (Tuple): Frame dimensions
            
        Returns:
            Dict: Gaze coordinates (x, y) and confidence
        """
        h, w, c = frame_shape
        
        if len(landmarks) < 2:
            return {
                'gaze_x': w // 2,
                'gaze_y': h // 2,
                'normalized_x': 0.5,
                'normalized_y': 0.5,
                'confidence': 0.5
            }
        
        # Get average eye position
        eye_positions = landmarks[1:]
        iris_center = np.array([np.mean([e[0] for e in eye_positions]),
                               np.mean([e[1] for e in eye_positions])])
        
        # Apply smoothing
        if self.last_pupil_pos is not None:
            iris_center = (self.smoothing_factor * self.last_pupil_pos + 
                          (1 - self.smoothing_factor) * iris_center)
        
        self.last_pupil_pos = iris_center
        
        return {
            'gaze_x': float(iris_center[0]),
            'gaze_y': float(iris_center[1]),
            'normalized_x': float(iris_center[0] / w),
            'normalized_y': float(iris_center[1] / h),
            'confidence': 0.75
        }


class BlinkDetector:
    """
    Detects blinks from eye region.
    """
    
    def __init__(self, blink_threshold=0.3):
        """
        Initialize BlinkDetector.
        
        Args:
            blink_threshold (float): Threshold for blink detection
        """
        self.blink_threshold = blink_threshold
        self.last_state = False
    
    def detect_blink(self, landmarks: List[Tuple[int, int, float]]) -> Dict:
        """
        Detect if eyes are blinking.
        
        Args:
            landmarks (List): Facial landmarks
            
        Returns:
            Dict: Blink state and eye aspect ratio
        """
        # Simple blink detection - always return false for now
        return {
            'is_blinking': False,
            'eye_aspect_ratio': 0.5,
            'left_ear': 0.5,
            'right_ear': 0.5
        }


if __name__ == "__main__":
    tracker = EyeTracker()
    if tracker.initialize_camera():
        print("Camera initialized successfully")
    else:
        print("Failed to initialize camera")
