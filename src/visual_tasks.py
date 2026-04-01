"""
Visual Tasks Module
===================

This module provides interactive visual tasks for eye movement analysis.
Designed for users of all ages, including small children who cannot read.

Tasks:
- Object Tracking: Follow a moving ball/star
- Dot Following: Follow dots appearing at different positions
- Pattern Tracking: Follow sequential shapes
- Reading Task: Optional text reading for older users

Author: ML Team
Date: 2026
"""

import cv2
import numpy as np
import pygame
import time
import logging
import os
from typing import List, Tuple, Dict, Optional
from enum import Enum

from .config import LOGS_DIR

# Setup logging
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, 'visual_tasks.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TaskType(Enum):
    """Types of visual tasks."""
    OBJECT_TRACKING = "object_tracking"
    DOT_FOLLOWING = "dot_following"
    PATTERN_TRACKING = "pattern_tracking"
    READING_TASK = "reading_task"


class VisualTask:
    """
    Base class for visual tasks.

    Provides common functionality for all visual tasks.
    """

    def __init__(self, screen_width=1280, screen_height=720, duration=30):
        """
        Initialize visual task.

        Args:
            screen_width (int): Screen width in pixels
            screen_height (int): Screen height in pixels
            duration (int): Task duration in seconds
        """
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.duration = duration
        self.start_time = None
        self.is_running = False
        self.gaze_data = []  # Store (timestamp, x, y) tuples

        # Initialize Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((screen_width, screen_height))
        pygame.display.set_caption("Eye Movement Analysis")
        self.clock = pygame.time.Clock()

        # Colors
        self.colors = {
            'white': (255, 255, 255),
            'black': (0, 0, 0),
            'red': (255, 0, 0),
            'green': (0, 255, 0),
            'blue': (0, 0, 255),
            'yellow': (255, 255, 0),
            'purple': (128, 0, 128),
            'orange': (255, 165, 0),
            'pink': (255, 192, 203),
            'cyan': (0, 255, 255)
        }

        logger.info(f"VisualTask initialized: {screen_width}x{screen_height}")

    def start_task(self):
        """Start the visual task."""
        self.start_time = time.time()
        self.is_running = True
        self.gaze_data = []
        logger.info("Visual task started")

    def stop_task(self):
        """Stop the visual task."""
        self.is_running = False
        logger.info("Visual task stopped")

    def record_gaze(self, gaze_x: float, gaze_y: float):
        """
        Record gaze coordinates.

        Args:
            gaze_x (float): Normalized gaze x coordinate (0-1)
            gaze_y (float): Normalized gaze y coordinate (0-1)
        """
        if self.is_running:
            timestamp = time.time() - self.start_time
            self.gaze_data.append((timestamp, gaze_x, gaze_y))

    def get_gaze_data(self) -> List[Tuple[float, float, float]]:
        """
        Get recorded gaze data.

        Returns:
            List[Tuple]: List of (timestamp, x, y) tuples
        """
        return self.gaze_data.copy()

    def draw_instruction_text(self, text: str, font_size=48, color='black'):
        """
        Draw instruction text on screen.

        Args:
            text (str): Text to display
            font_size (int): Font size
            color (str): Color name
        """
        font = pygame.font.Font(None, font_size)
        text_surface = font.render(text, True, self.colors[color])
        text_rect = text_surface.get_rect(center=(self.screen_width // 2, self.screen_height // 2))
        self.screen.blit(text_surface, text_rect)

    def cleanup(self):
        """Clean up resources."""
        pygame.quit()


class ObjectTrackingTask(VisualTask):
    """
    Object Tracking Task: Follow a moving ball/star across the screen.

    Suitable for all ages, especially children.
    """

    def __init__(self, screen_width=1280, screen_height=720, duration=30):
        super().__init__(screen_width, screen_height, duration)
        self.object_pos = [screen_width // 2, screen_height // 2]
        self.object_size = 50
        self.speed = 3
        self.direction = [1, 1]  # Movement direction
        self.path_points = []  # Store object path for analysis

    def update_object_position(self):
        """Update the position of the moving object."""
        # Update position
        self.object_pos[0] += self.speed * self.direction[0]
        self.object_pos[1] += self.speed * self.direction[1]

        # Bounce off walls
        if self.object_pos[0] <= self.object_size or self.object_pos[0] >= self.screen_width - self.object_size:
            self.direction[0] *= -1
        if self.object_pos[1] <= self.object_size or self.object_pos[1] >= self.screen_height - self.object_size:
            self.direction[1] *= -1

        # Store path point
        if self.is_running:
            timestamp = time.time() - self.start_time
            self.path_points.append((timestamp, self.object_pos[0], self.object_pos[1]))

    def draw_object(self):
        """Draw the moving object (star shape)."""
        x, y = self.object_pos

        # Draw star shape
        points = []
        for i in range(10):
            angle = i * 36 * np.pi / 180  # 36 degrees per point
            radius = self.object_size if i % 2 == 0 else self.object_size // 2
            px = x + radius * np.cos(angle)
            py = y + radius * np.sin(angle)
            points.append((px, py))

        pygame.draw.polygon(self.screen, self.colors['yellow'], points)

    def run_task(self) -> Dict:
        """
        Run the object tracking task.

        Returns:
            Dict: Task results including gaze data and object path
        """
        self.start_task()

        # Show instructions
        self.screen.fill(self.colors['white'])
        self.draw_instruction_text("Follow the moving star with your eyes!", 60, 'blue')
        pygame.display.flip()
        time.sleep(3)

        # Main task loop
        while self.is_running and (time.time() - self.start_time) < self.duration:
            self.screen.fill(self.colors['white'])

            # Update and draw object
            self.update_object_position()
            self.draw_object()

            # Draw progress bar
            progress = (time.time() - self.start_time) / self.duration
            bar_width = int(self.screen_width * progress)
            pygame.draw.rect(self.screen, self.colors['green'],
                           (0, self.screen_height - 20, bar_width, 20))

            pygame.display.flip()
            self.clock.tick(60)

            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.stop_task()
                    break

        self.stop_task()

        return {
            'task_type': TaskType.OBJECT_TRACKING.value,
            'gaze_data': self.get_gaze_data(),
            'object_path': self.path_points,
            'duration': time.time() - self.start_time
        }



# --- PATCH START: Integrate real-time pupil tracking with dot movement ---
from .eye_tracking import EyeTracker, PupilDetector

class DotFollowingTask(VisualTask):
    """
    Dot Following Task: Follow dots appearing at different screen positions.

    Tests saccadic eye movements and reaction time.
    Now records pupil position in sync with dot movement.
    """

    def __init__(self, screen_width=1280, screen_height=720, duration=30):
        super().__init__(screen_width, screen_height, duration)
        self.dot_positions = self._generate_dot_sequence()
        self.current_dot_index = 0
        self.dot_appearance_time = 0
        self.dot_duration = 1.5  # seconds each dot is visible
        self.reaction_times = []
        # Eye tracking
        self.eye_tracker = EyeTracker()
        self.pupil_detector = PupilDetector()
        self.pupil_data = []  # (timestamp, gaze_x, gaze_y, dot_x, dot_y)

    def _generate_dot_sequence(self) -> List[Tuple[int, int]]:
        """Generate a sequence of dot positions."""
        positions = []
        num_dots = 20
        for i in range(num_dots):
            margin = 100
            x = np.random.randint(margin, self.screen_width - margin)
            y = np.random.randint(margin, self.screen_height - margin)
            positions.append((x, y))
        return positions

    def run_task(self) -> Dict:
        """
        Run the dot following task with real-time pupil tracking.

        Returns:
            Dict: Task results
        """
        self.start_task()

        # Show instructions
        self.screen.fill(self.colors['white'])
        self.draw_instruction_text("Follow the dots with your eyes as they appear!", 60, 'blue')
        pygame.display.flip()
        time.sleep(3)

        # Initialize camera
        if not self.eye_tracker.initialize_camera():
            logger.error("Failed to initialize camera for pupil tracking.")
            self.stop_task()
            return {'error': 'Camera initialization failed'}

        self.dot_appearance_time = time.time()

        # Main task loop
        while self.is_running and self.current_dot_index < len(self.dot_positions):
            self.screen.fill(self.colors['white'])

            # Check if current dot should disappear
            if time.time() - self.dot_appearance_time > self.dot_duration:
                self.current_dot_index += 1
                if self.current_dot_index < len(self.dot_positions):
                    self.dot_appearance_time = time.time()

            # Draw current dot
            if self.current_dot_index < len(self.dot_positions):
                dot_x, dot_y = self.dot_positions[self.current_dot_index]
                pygame.draw.circle(self.screen, self.colors['red'], (dot_x, dot_y), 30)
                # Draw upcoming dots faintly
                for i in range(min(3, len(self.dot_positions) - self.current_dot_index - 1)):
                    next_x, next_y = self.dot_positions[self.current_dot_index + i + 1]
                    pygame.draw.circle(self.screen, self.colors['gray'], (next_x, next_y), 15)

                # --- Real-time pupil tracking ---
                # Capture webcam frame and detect pupil
                success, frame = self.eye_tracker.get_frame()
                if success and frame is not None:
                    ok, landmarks = self.eye_tracker.detect_face_landmarks(frame)
                    if ok and landmarks is not None:
                        gaze = self.pupil_detector.detect_gaze_coordinates(landmarks['landmarks'], landmarks['frame_shape'])
                        # Record pupil position (normalized), dot position (absolute)
                        timestamp = time.time() - self.start_time
                        self.pupil_data.append({
                            'timestamp': timestamp,
                            'gaze_x': gaze['normalized_x'],
                            'gaze_y': gaze['normalized_y'],
                            'dot_x': dot_x,
                            'dot_y': dot_y
                        })
                        # Optionally, also call record_gaze for compatibility
                        self.record_gaze(gaze['normalized_x'], gaze['normalized_y'])

            # Draw progress
            progress = self.current_dot_index / len(self.dot_positions)
            bar_width = int(self.screen_width * progress)
            pygame.draw.rect(self.screen, self.colors['green'],
                           (0, self.screen_height - 20, bar_width, 20))

            pygame.display.flip()
            self.clock.tick(30)  # Lower FPS to match webcam

            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.stop_task()
                    break

        self.eye_tracker.release()
        self.stop_task()

        return {
            'task_type': TaskType.DOT_FOLLOWING.value,
            'gaze_data': self.get_gaze_data(),
            'dot_positions': self.dot_positions,
            'pupil_data': self.pupil_data,
            'reaction_times': self.reaction_times,
            'duration': time.time() - self.start_time
        }
# --- PATCH END ---


class PatternTrackingTask(VisualTask):
    """
    Pattern Tracking Task: Follow sequential shapes appearing on screen.

    Tests pattern recognition and smooth pursuit.
    """

    def __init__(self, screen_width=1280, screen_height=720, duration=30):
        super().__init__(screen_width, screen_height, duration)
        self.shapes = ['circle', 'square', 'triangle', 'star']
        self.shape_sequence = self._generate_shape_sequence()
        self.current_shape_index = 0
        self.shape_appearance_time = 0
        self.shape_duration = 2.0

    def _generate_shape_sequence(self) -> List[Dict]:
        """Generate a sequence of shapes with positions."""
        sequence = []
        num_shapes = 15

        for i in range(num_shapes):
            shape = {
                'type': np.random.choice(self.shapes),
                'x': np.random.randint(200, self.screen_width - 200),
                'y': np.random.randint(200, self.screen_height - 200),
                'size': np.random.randint(40, 80),
                'color': np.random.choice(list(self.colors.keys())[2:])  # Skip white/black
            }
            sequence.append(shape)

        return sequence

    def draw_shape(self, shape: Dict):
        """Draw a shape on screen."""
        x, y = shape['x'], shape['y']
        size = shape['size']
        color = self.colors[shape['color']]

        if shape['type'] == 'circle':
            pygame.draw.circle(self.screen, color, (x, y), size)
        elif shape['type'] == 'square':
            rect = pygame.Rect(x - size, y - size, size * 2, size * 2)
            pygame.draw.rect(self.screen, color, rect)
        elif shape['type'] == 'triangle':
            points = [
                (x, y - size),
                (x - size, y + size),
                (x + size, y + size)
            ]
            pygame.draw.polygon(self.screen, color, points)
        elif shape['type'] == 'star':
            # Simple star shape
            points = []
            for i in range(10):
                angle = i * 36 * np.pi / 180
                radius = size if i % 2 == 0 else size // 2
                px = x + radius * np.cos(angle)
                py = y + radius * np.sin(angle)
                points.append((px, py))
            pygame.draw.polygon(self.screen, color, points)

    def run_task(self) -> Dict:
        """
        Run the pattern tracking task.

        Returns:
            Dict: Task results
        """
        self.start_task()

        # Show instructions
        self.screen.fill(self.colors['white'])
        self.draw_instruction_text("Follow the shapes with your eyes!", 60, 'blue')
        pygame.display.flip()
        time.sleep(3)

        # Main task loop
        while self.is_running and self.current_shape_index < len(self.shape_sequence):
            self.screen.fill(self.colors['white'])

            # Check if current shape should change
            if time.time() - self.shape_appearance_time > self.shape_duration:
                self.current_shape_index += 1
                if self.current_shape_index < len(self.shape_sequence):
                    self.shape_appearance_time = time.time()

            # Draw current shape
            if self.current_shape_index < len(self.shape_sequence):
                current_shape = self.shape_sequence[self.current_shape_index]
                self.draw_shape(current_shape)

                # Draw shape name
                font = pygame.font.Font(None, 36)
                text = font.render(f"Follow the {current_shape['type']}!", True, self.colors['black'])
                self.screen.blit(text, (50, 50))

            # Draw progress
            progress = self.current_shape_index / len(self.shape_sequence)
            bar_width = int(self.screen_width * progress)
            pygame.draw.rect(self.screen, self.colors['green'],
                           (0, self.screen_height - 20, bar_width, 20))

            pygame.display.flip()
            self.clock.tick(60)

            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.stop_task()
                    break

        self.stop_task()

        return {
            'task_type': TaskType.PATTERN_TRACKING.value,
            'gaze_data': self.get_gaze_data(),
            'shape_sequence': self.shape_sequence,
            'duration': time.time() - self.start_time
        }


class ReadingTask(VisualTask):
    """
    Reading Task: Display text for reading (optional for older users).

    Tests reading-related eye movements.
    """

    def __init__(self, screen_width=1280, screen_height=720, duration=60):
        super().__init__(screen_width, screen_height, duration)
        self.text_lines = [
            "The quick brown fox jumps over the lazy dog.",
            "Reading helps us learn new things every day.",
            "Eye movements show how we process information.",
            "This test analyzes how your eyes move while reading.",
            "Please read the text carefully and naturally."
        ]
        self.current_line = 0
        self.line_change_time = 0
        self.line_duration = 8.0  # seconds per line

    def run_task(self) -> Dict:
        """
        Run the reading task.

        Returns:
            Dict: Task results
        """
        self.start_task()

        # Show instructions
        self.screen.fill(self.colors['white'])
        self.draw_instruction_text("Read the text as it appears on screen", 60, 'blue')
        pygame.display.flip()
        time.sleep(3)

        self.line_change_time = time.time()

        # Main task loop
        while self.is_running and (time.time() - self.start_time) < self.duration:
            self.screen.fill(self.colors['white'])

            # Check if line should change
            if time.time() - self.line_change_time > self.line_duration:
                self.current_line = (self.current_line + 1) % len(self.text_lines)
                self.line_change_time = time.time()

            # Draw current text line
            font = pygame.font.Font(None, 48)
            text = self.text_lines[self.current_line]
            text_surface = font.render(text, True, self.colors['black'])
            text_rect = text_surface.get_rect(center=(self.screen_width // 2, self.screen_height // 2))
            self.screen.blit(text_surface, text_rect)

            # Draw progress
            progress = (time.time() - self.start_time) / self.duration
            bar_width = int(self.screen_width * progress)
            pygame.draw.rect(self.screen, self.colors['green'],
                           (0, self.screen_height - 20, bar_width, 20))

            pygame.display.flip()
            self.clock.tick(60)

            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.stop_task()
                    break

        self.stop_task()

        return {
            'task_type': TaskType.READING_TASK.value,
            'gaze_data': self.get_gaze_data(),
            'text_lines': self.text_lines,
            'duration': time.time() - self.start_time
        }


class VisualTaskManager:
    """
    Manages different visual tasks and coordinates eye tracking.
    """

    def __init__(self, eye_tracker=None):
        """
        Initialize task manager.

        Args:
            eye_tracker: EyeTracker instance for gaze recording
        """
        self.eye_tracker = eye_tracker
        self.tasks = {
            TaskType.OBJECT_TRACKING: ObjectTrackingTask,
            TaskType.DOT_FOLLOWING: DotFollowingTask,
            TaskType.PATTERN_TRACKING: PatternTrackingTask,
            TaskType.READING_TASK: ReadingTask
        }
        self.results = []

    def run_task(self, task_type: TaskType, **kwargs) -> Dict:
        """
        Run a specific visual task.

        Args:
            task_type (TaskType): Type of task to run
            **kwargs: Task-specific parameters

        Returns:
            Dict: Task results
        """
        if task_type not in self.tasks:
            raise ValueError(f"Unknown task type: {task_type}")

        task_class = self.tasks[task_type]
        task = task_class(**kwargs)

        # Run task with eye tracking
        result = task.run_task()

        # Store results
        self.results.append(result)

        # Cleanup
        task.cleanup()

        return result

    def get_all_results(self) -> List[Dict]:
        """
        Get results from all completed tasks.

        Returns:
            List[Dict]: List of task results
        """
        return self.results.copy()

    def save_results(self, filename: str):
        """
        Save task results to file.

        Args:
            filename (str): Output filename
        """
        import json
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)
        logger.info(f"Results saved to {filename}")