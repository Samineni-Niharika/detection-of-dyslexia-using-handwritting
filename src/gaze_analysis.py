"""
Gaze Analysis Module
====================

This module analyzes gaze data from visual tasks and extracts features
for dyslexia detection.

Features extracted:
- Fixation duration and count
- Saccade length and velocity
- Smooth pursuit accuracy
- Number of regressions
- Blink rate and patterns
- Reaction time to targets

Author: ML Team
Date: 2026
"""

import numpy as np
import pandas as pd
import logging
import os
from typing import List, Tuple, Dict, Optional
from scipy import stats
from scipy.spatial.distance import euclidean

from .config import LOGS_DIR

# Setup logging
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, 'gaze_analysis.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class GazeAnalyzer:
    """
    Analyzes gaze data and extracts eye movement features.

    Processes raw gaze coordinates to identify fixations, saccades,
    and other patterns indicative of reading difficulties.
    """

    def __init__(self, screen_width=1280, screen_height=720, sampling_rate=30):
        """
        Initialize GazeAnalyzer.

        Args:
            screen_width (int): Screen width in pixels
            screen_height (int): Screen height in pixels
            sampling_rate (int): Expected sampling rate in Hz
        """
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.sampling_rate = sampling_rate

        # Analysis parameters
        self.fixation_threshold = 50  # pixels - distance threshold for fixation
        self.saccade_velocity_threshold = 100  # pixels/second - velocity threshold for saccade
        self.min_fixation_duration = 0.1  # seconds - minimum fixation duration
        self.blink_threshold = 0.05  # seconds - minimum blink duration

        logger.info("GazeAnalyzer initialized")

    def analyze_gaze_data(self, gaze_data: List[Tuple[float, float, float]],
                         task_info: Optional[Dict] = None) -> Dict:
        """
        Analyze gaze data and extract features.

        Args:
            gaze_data (List): List of (timestamp, x, y) tuples
            task_info (Dict): Additional task-specific information

        Returns:
            Dict: Extracted features
        """
        if gaze_data is None or (isinstance(gaze_data, (list, tuple)) and len(gaze_data) == 0) or (isinstance(gaze_data, np.ndarray) and gaze_data.size == 0):
            logger.warning("No gaze data provided")
            return {}

        # Convert to numpy array for easier processing
        gaze_array = np.array(gaze_data)
        timestamps = gaze_array[:, 0]
        gaze_x = gaze_array[:, 1] * self.screen_width  # Convert to pixels
        gaze_y = gaze_array[:, 2] * self.screen_height

        # Basic statistics
        features = {
            'total_duration': timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0,
            'total_samples': len(gaze_data),
            'mean_gaze_x': float(np.mean(gaze_x)),
            'mean_gaze_y': float(np.mean(gaze_y)),
            'std_gaze_x': float(np.std(gaze_x)),
            'std_gaze_y': float(np.std(gaze_y)),
            'gaze_range_x': float(np.ptp(gaze_x)),
            'gaze_range_y': float(np.ptp(gaze_y))
        }

        # Detect fixations and saccades
        fixations, saccades = self._detect_fixations_saccades(gaze_x, gaze_y, timestamps)
        features.update(fixations)
        features.update(saccades)

        # Analyze smooth pursuit if task info available
        if task_info and 'object_path' in task_info:
            pursuit_features = self._analyze_smooth_pursuit(gaze_x, gaze_y, timestamps, task_info['object_path'])
            features.update(pursuit_features)

        # Analyze regressions
        regression_features = self._analyze_regressions(gaze_x, gaze_y, timestamps)
        features.update(regression_features)

        # Calculate velocity and acceleration
        velocity_features = self._calculate_velocity_features(gaze_x, gaze_y, timestamps)
        features.update(velocity_features)

        logger.info(f"Extracted {len(features)} features from gaze data")
        return features

    def _detect_fixations_saccades(self, gaze_x: np.ndarray, gaze_y: np.ndarray,
                                  timestamps: np.ndarray) -> Tuple[Dict, Dict]:
        """
        Detect fixations and saccades in gaze data.

        Args:
            gaze_x, gaze_y (np.ndarray): Gaze coordinates
            timestamps (np.ndarray): Time stamps

        Returns:
            Tuple[Dict, Dict]: Fixation and saccade features
        """
        # Calculate velocities
        dt = np.diff(timestamps)
        dx = np.diff(gaze_x)
        dy = np.diff(gaze_y)

        # Avoid division by zero
        dt = np.where(dt == 0, 1e-6, dt)

        velocities = np.sqrt(dx**2 + dy**2) / dt

        # Detect saccades (high velocity movements)
        saccade_mask = velocities > self.saccade_velocity_threshold

        # Detect fixations (low velocity periods)
        fixation_mask = velocities < self.saccade_velocity_threshold

        # Group consecutive fixations
        fixation_groups = self._group_consecutive(fixation_mask)

        # Calculate fixation features
        fixation_durations = []
        fixation_positions = []

        for group in fixation_groups:
            if len(group) > 0:
                duration = timestamps[group[-1]] - timestamps[group[0]]
                if duration >= self.min_fixation_duration:
                    fixation_durations.append(duration)
                    # Average position during fixation
                    avg_x = np.mean(gaze_x[group])
                    avg_y = np.mean(gaze_y[group])
                    fixation_positions.append((avg_x, avg_y))

        # Calculate saccade features
        saccade_lengths = []
        if np.any(saccade_mask):
            saccade_indices = np.where(saccade_mask)[0]
            for idx in saccade_indices:
                if idx > 0 and idx < len(gaze_x) - 1:
                    start_pos = np.array([gaze_x[idx], gaze_y[idx]])
                    end_pos = np.array([gaze_x[idx+1], gaze_y[idx+1]])
                    length = euclidean(start_pos, end_pos)
                    saccade_lengths.append(length)

        fixation_features = {
            'num_fixations': len(fixation_durations),
            'mean_fixation_duration': float(np.mean(fixation_durations)) if fixation_durations else 0,
            'std_fixation_duration': float(np.std(fixation_durations)) if fixation_durations else 0,
            'total_fixation_time': float(np.sum(fixation_durations)),
            'fixation_rate': len(fixation_durations) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0
        }

        saccade_features = {
            'num_saccades': len(saccade_lengths),
            'mean_saccade_length': float(np.mean(saccade_lengths)) if saccade_lengths else 0,
            'std_saccade_length': float(np.std(saccade_lengths)) if saccade_lengths else 0,
            'max_saccade_length': float(np.max(saccade_lengths)) if saccade_lengths else 0,
            'saccade_rate': len(saccade_lengths) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0
        }

        return fixation_features, saccade_features

    def _analyze_smooth_pursuit(self, gaze_x: np.ndarray, gaze_y: np.ndarray,
                               timestamps: np.ndarray, object_path: List[Tuple[float, float, float]]) -> Dict:
        """
        Analyze smooth pursuit accuracy for object tracking tasks.

        Args:
            gaze_x, gaze_y (np.ndarray): Gaze coordinates
            timestamps (np.ndarray): Time stamps
            object_path (List): Object positions over time (timestamp, x, y)

        Returns:
            Dict: Smooth pursuit features
        """
        if not object_path:
            return {'pursuit_accuracy': 0, 'mean_distance_to_target': 0}

        # Convert object path to arrays
        obj_timestamps = np.array([p[0] for p in object_path])
        obj_x = np.array([p[1] for p in object_path])
        obj_y = np.array([p[2] for p in object_path])

        # Interpolate object positions to match gaze timestamps
        obj_x_interp = np.interp(timestamps, obj_timestamps, obj_x)
        obj_y_interp = np.interp(timestamps, obj_timestamps, obj_y)

        # Calculate distances between gaze and object
        distances = np.sqrt((gaze_x - obj_x_interp)**2 + (gaze_y - obj_y_interp)**2)

        # Calculate pursuit accuracy (inverse of average distance)
        mean_distance = np.mean(distances)
        pursuit_accuracy = 1.0 / (1.0 + mean_distance / 100)  # Normalize to 0-1

        return {
            'pursuit_accuracy': float(pursuit_accuracy),
            'mean_distance_to_target': float(mean_distance),
            'std_distance_to_target': float(np.std(distances)),
            'max_distance_to_target': float(np.max(distances))
        }

    def _analyze_regressions(self, gaze_x: np.ndarray, gaze_y: np.ndarray,
                           timestamps: np.ndarray) -> Dict:
        """
        Analyze regressive eye movements (backward saccades).

        Args:
            gaze_x, gaze_y (np.ndarray): Gaze coordinates
            timestamps (np.ndarray): Time stamps

        Returns:
            Dict: Regression features
        """
        # Calculate horizontal movement direction
        dx = np.diff(gaze_x)

        # Detect leftward movements (regressions in reading)
        regression_mask = dx < -20  # Significant leftward movement

        num_regressions = np.sum(regression_mask)

        # Calculate regression rate
        total_time = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 1
        regression_rate = num_regressions / total_time

        return {
            'num_regressions': int(num_regressions),
            'regression_rate': float(regression_rate),
            'regression_ratio': float(num_regressions / len(dx)) if len(dx) > 0 else 0
        }

    def _calculate_velocity_features(self, gaze_x: np.ndarray, gaze_y: np.ndarray,
                                   timestamps: np.ndarray) -> Dict:
        """
        Calculate velocity and acceleration features.

        Args:
            gaze_x, gaze_y (np.ndarray): Gaze coordinates
            timestamps (np.ndarray): Time stamps

        Returns:
            Dict: Velocity features
        """
        if len(timestamps) < 3:
            return {
                'mean_velocity': 0,
                'max_velocity': 0,
                'mean_acceleration': 0
            }

        # Calculate velocities
        dt = np.diff(timestamps)
        dx = np.diff(gaze_x)
        dy = np.diff(gaze_y)

        # Avoid division by zero
        dt = np.where(dt == 0, 1e-6, dt)

        velocities = np.sqrt(dx**2 + dy**2) / dt

        # Calculate accelerations
        dt2 = dt[:-1]
        dv = np.diff(velocities)
        dt2 = np.where(dt2 == 0, 1e-6, dt2)
        accelerations = dv / dt2

        return {
            'mean_velocity': float(np.mean(velocities)),
            'max_velocity': float(np.max(velocities)),
            'std_velocity': float(np.std(velocities)),
            'mean_acceleration': float(np.mean(np.abs(accelerations))),
            'max_acceleration': float(np.max(np.abs(accelerations)))
        }

    def analyze_blink_data(self, blink_data: List[Tuple[float, bool]]) -> Dict:
        """
        Analyze blink patterns from eye tracking data.

        Args:
            blink_data (List): List of (timestamp, is_blinking) tuples

        Returns:
            Dict: Blink features
        """
        if not blink_data:
            return {'blink_rate': 0, 'mean_blink_duration': 0}

        blink_array = np.array(blink_data)
        timestamps = blink_array[:, 0]
        is_blinking = blink_array[:, 1].astype(bool)

        total_duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 1

        # Detect blink events
        blink_starts = []
        blink_ends = []
        in_blink = False

        for i, blinking in enumerate(is_blinking):
            if blinking and not in_blink:
                blink_starts.append(i)
                in_blink = True
            elif not blinking and in_blink:
                blink_ends.append(i)
                in_blink = False

        # Calculate blink durations
        blink_durations = []
        for start, end in zip(blink_starts, blink_ends):
            duration = timestamps[end] - timestamps[start]
            if duration >= self.blink_threshold:
                blink_durations.append(duration)

        blink_rate = len(blink_durations) / total_duration * 60  # blinks per minute

        return {
            'num_blinks': len(blink_durations),
            'blink_rate': float(blink_rate),
            'mean_blink_duration': float(np.mean(blink_durations)) if blink_durations else 0,
            'std_blink_duration': float(np.std(blink_durations)) if blink_durations else 0
        }

    @staticmethod
    def _group_consecutive(mask: np.ndarray) -> List[np.ndarray]:
        """
        Group consecutive True values in a boolean mask.

        Args:
            mask (np.ndarray): Boolean mask

        Returns:
            List[np.ndarray]: Groups of consecutive indices
        """
        if not np.any(mask):
            return []

        # Find transitions
        diff = np.diff(np.r_[False, mask, False].astype(int))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]

        groups = []
        for start, end in zip(starts, ends):
            groups.append(np.arange(start, end))

        return groups

    def combine_task_results(self, task_results: List[Dict]) -> Dict:
        """
        Combine features from multiple tasks.

        Args:
            task_results (List[Dict]): Results from individual tasks

        Returns:
            Dict: Combined features
        """
        if not task_results:
            return {}

        combined_features = {}

        # Aggregate features across tasks
        for task_result in task_results:
            task_type = task_result.get('task_type', 'unknown')
            gaze_data = task_result.get('gaze_data', [])

            if gaze_data:
                task_features = self.analyze_gaze_data(gaze_data, task_result)

                # Prefix features with task type
                for key, value in task_features.items():
                    combined_key = f"{task_type}_{key}"
                    combined_features[combined_key] = value

        # Calculate overall statistics
        if combined_features:
            # Average fixation duration across tasks
            fixation_keys = [k for k in combined_features.keys() if 'fixation_duration' in k]
            if fixation_keys:
                combined_features['overall_mean_fixation_duration'] = np.mean(
                    [combined_features[k] for k in fixation_keys]
                )

            # Total number of saccades
            saccade_keys = [k for k in combined_features.keys() if k.startswith('num_saccades')]
            if saccade_keys:
                combined_features['overall_total_saccades'] = np.sum(
                    [combined_features[k] for k in saccade_keys]
                )

        return combined_features