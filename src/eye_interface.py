"""
Eye Movement Analysis Interface
===============================

This module provides a child-friendly interface for eye movement analysis.
Features large visual elements, animations, and simple interactions suitable
for users of all ages, including small children.

Interface components:
- Task selection screen
- Real-time eye tracking visualization
- Progress indicators
- Results display with animations

Author: ML Team
Date: 2026
"""

import pygame
import cv2
import numpy as np
import time
import logging
import os
import threading
from typing import Dict, List, Optional, Tuple
from enum import Enum

from .config import LOGS_DIR
from .eye_tracking import EyeTracker
from .visual_tasks import VisualTaskManager, TaskType
from .gaze_analysis import GazeAnalyzer
from .eye_ml_model import EyeMovementClassifier

# Setup logging
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, 'eye_interface.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class InterfaceState(Enum):
    """States of the eye tracking interface."""
    WELCOME = "welcome"
    CALIBRATION = "calibration"
    TASK_SELECTION = "task_selection"
    TASK_RUNNING = "task_running"
    ANALYSIS = "analysis"
    RESULTS = "results"
    SETTINGS = "settings"


class EyeTrackingInterface:
    """
    Child-friendly interface for eye movement analysis.

    Provides animated, colorful interface with large buttons and
    simple navigation suitable for all age groups.
    """

    def __init__(self, screen_width=1280, screen_height=720):
        """
        Initialize the eye tracking interface.

        Args:
            screen_width (int): Screen width in pixels
            screen_height (int): Screen height in pixels
        """
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.current_state = InterfaceState.WELCOME

        # Initialize Pygame
        pygame.init()
        pygame.mixer.init()  # For sound effects
        self.screen = pygame.display.set_mode((screen_width, screen_height))
        pygame.display.set_caption("Eye Movement Fun Game!")
        self.clock = pygame.time.Clock()
        self.font_large = pygame.font.Font(None, 72)
        self.font_medium = pygame.font.Font(None, 48)
        self.font_small = pygame.font.Font(None, 36)

        # Colors (bright and child-friendly)
        self.colors = {
            'white': (255, 255, 255),
            'black': (0, 0, 0),
            'red': (255, 100, 100),
            'green': (100, 255, 100),
            'blue': (100, 100, 255),
            'yellow': (255, 255, 100),
            'purple': (200, 100, 255),
            'orange': (255, 165, 0),
            'pink': (255, 192, 203),
            'cyan': (0, 255, 255),
            'light_blue': (173, 216, 230),
            'light_green': (144, 238, 144),
            'light_yellow': (255, 255, 224)
        }

        # Initialize components
        self.eye_tracker = EyeTracker()
        self.task_manager = VisualTaskManager(self.eye_tracker)
        self.gaze_analyzer = GazeAnalyzer(screen_width, screen_height)
        self.ml_classifier = EyeMovementClassifier('random_forest')

        # State variables
        self.selected_task = None
        self.current_task_results = None
        self.analysis_results = None
        self.eye_tracking_active = False
        self.gaze_thread = None

        # Animation variables
        self.animation_time = 0
        self.pulse_scale = 1.0

        # Load sounds (optional)
        self._load_sounds()

        logger.info("EyeTrackingInterface initialized")

    def _load_sounds(self):
        """Load sound effects for the interface."""
        try:
            # These would be actual sound files in a real implementation
            self.sounds = {
                'button_click': None,
                'task_complete': None,
                'celebration': None
            }
        except:
            self.sounds = {}

    def run(self):
        """Main interface loop."""
        logger.info("Starting eye tracking interface")

        running = True
        while running:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self._handle_click(event.pos)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

            # Update animation
            self.animation_time += 1
            self.pulse_scale = 1.0 + 0.1 * np.sin(self.animation_time * 0.1)

            # Draw current state
            self._draw_current_state()

            # Update display
            pygame.display.flip()
            self.clock.tick(60)

        # Cleanup
        self._cleanup()
        logger.info("Eye tracking interface closed")

    def _handle_click(self, pos: Tuple[int, int]):
        """Handle mouse click events."""
        if self.current_state == InterfaceState.WELCOME:
            self._handle_welcome_click(pos)
        elif self.current_state == InterfaceState.TASK_SELECTION:
            self._handle_task_selection_click(pos)
        elif self.current_state == InterfaceState.RESULTS:
            self._handle_results_click(pos)

    def _handle_welcome_click(self, pos: Tuple[int, int]):
        """Handle clicks on welcome screen."""
        button_rect = pygame.Rect(self.screen_width//2 - 150, self.screen_height//2 + 50, 300, 80)
        if button_rect.collidepoint(pos):
            self.current_state = InterfaceState.TASK_SELECTION

    def _handle_task_selection_click(self, pos: Tuple[int, int]):
        """Handle clicks on task selection screen."""
        button_width = 250
        button_height = 100
        spacing = 20

        tasks = [
            (TaskType.OBJECT_TRACKING, "Follow the Star!", (255, 255, 100)),
            (TaskType.DOT_FOLLOWING, "Follow the Dots!", (100, 255, 100)),
            (TaskType.PATTERN_TRACKING, "Follow Shapes!", (100, 100, 255)),
            (TaskType.READING_TASK, "Read Words!", (255, 100, 100))
        ]

        for i, (task_type, label, color) in enumerate(tasks):
            x = 100 + (i % 2) * (button_width + spacing)
            y = 200 + (i // 2) * (button_height + spacing)

            button_rect = pygame.Rect(x, y, button_width, button_height)
            if button_rect.collidepoint(pos):
                self.selected_task = task_type
                self.current_state = InterfaceState.TASK_RUNNING
                self._start_task()
                break

    def _handle_results_click(self, pos: Tuple[int, int]):
        """Handle clicks on results screen."""
        # Back to task selection
        back_button = pygame.Rect(50, self.screen_height - 100, 200, 60)
        if back_button.collidepoint(pos):
            self.current_state = InterfaceState.TASK_SELECTION
            self.current_task_results = None
            self.analysis_results = None

    def _start_task(self):
        """Start the selected visual task."""
        if not self.selected_task:
            return

        logger.info(f"Starting task: {self.selected_task.value}")

        # Start eye tracking in background
        self.eye_tracking_active = True
        self.gaze_thread = threading.Thread(target=self._run_eye_tracking)
        self.gaze_thread.daemon = True
        self.gaze_thread.start()

        # Run the visual task
        try:
            task_result = self.task_manager.run_task(self.selected_task)
            self.current_task_results = task_result

            # Analyze results
            self._analyze_results()

        except Exception as e:
            logger.error(f"Task execution failed: {str(e)}")
            self.current_task_results = None

        # Stop eye tracking
        self.eye_tracking_active = False
        if self.gaze_thread:
            self.gaze_thread.join(timeout=1.0)

        # Move to results
        self.current_state = InterfaceState.RESULTS

    def _run_eye_tracking(self):
        """Run eye tracking in background thread."""
        try:
            # Initialize camera
            if not self.eye_tracker.initialize_camera():
                logger.error("Failed to initialize camera")
                return

            logger.info("Eye tracking started")

            while self.eye_tracking_active:
                # Capture frame
                success, frame = self.eye_tracker.get_frame()
                if not success:
                    continue

                # Detect landmarks
                success, landmark_data = self.eye_tracker.detect_face_landmarks(frame)
                if success:
                    # Estimate gaze
                    gaze_info = self.eye_tracker.estimate_gaze_direction(
                        landmark_data['landmarks'],
                        landmark_data['frame_shape']
                    )

                    # Record gaze for current task
                    if hasattr(self.task_manager, '_current_task') and self.task_manager._current_task:
                        self.task_manager._current_task.record_gaze(
                            gaze_info.get('normalized_x', 0.5),
                            gaze_info.get('normalized_y', 0.5)
                        )

                time.sleep(1/30)  # 30 FPS

        except Exception as e:
            logger.error(f"Eye tracking error: {str(e)}")
        finally:
            self.eye_tracker.release()

    def _analyze_results(self):
        """Analyze task results and predict dyslexia risk."""
        if not self.current_task_results:
            return

        try:
            # Extract features from gaze data
            gaze_data = self.current_task_results.get('gaze_data', [])
            features = self.gaze_analyzer.analyze_gaze_data(gaze_data, self.current_task_results)

            # Make prediction
            if features is not None and (isinstance(features, dict) and len(features) > 0):
                prediction_result = self.ml_classifier.predict_single(features)
                self.analysis_results = {
                    'features': features,
                    'prediction': prediction_result
                }
            else:
                self.analysis_results = None

        except Exception as e:
            logger.error(f"Analysis failed: {str(e)}")
            self.analysis_results = None

    def _draw_current_state(self):
        """Draw the current interface state."""
        if self.current_state == InterfaceState.WELCOME:
            self._draw_welcome()
        elif self.current_state == InterfaceState.TASK_SELECTION:
            self._draw_task_selection()
        elif self.current_state == InterfaceState.TASK_RUNNING:
            self._draw_task_running()
        elif self.current_state == InterfaceState.RESULTS:
            self._draw_results()

    def _draw_welcome(self):
        """Draw welcome screen."""
        self.screen.fill(self.colors['light_blue'])

        # Title
        title_text = self.font_large.render("Eye Movement Game!", True, self.colors['black'])
        title_rect = title_text.get_rect(center=(self.screen_width//2, self.screen_height//2 - 100))
        self.screen.blit(title_text, title_rect)

        # Subtitle
        subtitle_text = self.font_medium.render("Let's play and learn about your eyes!", True, self.colors['black'])
        subtitle_rect = subtitle_text.get_rect(center=(self.screen_width//2, self.screen_height//2 - 20))
        self.screen.blit(subtitle_text, subtitle_rect)

        # Start button
        button_color = self.colors['green'] if self.pulse_scale > 1.0 else self.colors['light_green']
        button_rect = pygame.Rect(self.screen_width//2 - 150, self.screen_height//2 + 50, 300, 80)

        # Pulsing effect
        scaled_rect = button_rect.copy()
        scaled_rect.width = int(button_rect.width * self.pulse_scale)
        scaled_rect.height = int(button_rect.height * self.pulse_scale)
        scaled_rect.center = button_rect.center

        pygame.draw.rect(self.screen, button_color, scaled_rect, border_radius=20)
        pygame.draw.rect(self.screen, self.colors['black'], scaled_rect, 3, border_radius=20)

        button_text = self.font_medium.render("Start Playing!", True, self.colors['black'])
        text_rect = button_text.get_rect(center=button_rect.center)
        self.screen.blit(button_text, text_rect)

    def _draw_task_selection(self):
        """Draw task selection screen."""
        self.screen.fill(self.colors['light_yellow'])

        # Title
        title_text = self.font_large.render("Choose a Game!", True, self.colors['black'])
        title_rect = title_text.get_rect(center=(self.screen_width//2, 100))
        self.screen.blit(title_text, title_rect)

        # Task buttons
        tasks = [
            (TaskType.OBJECT_TRACKING, "Follow the Star!", self.colors['yellow']),
            (TaskType.DOT_FOLLOWING, "Follow the Dots!", self.colors['green']),
            (TaskType.PATTERN_TRACKING, "Follow Shapes!", self.colors['blue']),
            (TaskType.READING_TASK, "Read Words!", self.colors['red'])
        ]

        button_width = 250
        button_height = 100
        spacing = 20

        for i, (task_type, label, color) in enumerate(tasks):
            x = 100 + (i % 2) * (button_width + spacing)
            y = 200 + (i // 2) * (button_height + spacing)

            button_rect = pygame.Rect(x, y, button_width, button_height)

            # Hover effect
            mouse_pos = pygame.mouse.get_pos()
            if button_rect.collidepoint(mouse_pos):
                color = tuple(min(255, c + 50) for c in color)

            pygame.draw.rect(self.screen, color, button_rect, border_radius=15)
            pygame.draw.rect(self.screen, self.colors['black'], button_rect, 3, border_radius=15)

            # Task icon (simple shape)
            if task_type == TaskType.OBJECT_TRACKING:
                pygame.draw.circle(self.screen, self.colors['black'], (x + 50, y + 30), 20)
            elif task_type == TaskType.DOT_FOLLOWING:
                for j in range(3):
                    pygame.draw.circle(self.screen, self.colors['black'], (x + 30 + j*30, y + 30), 8)
            elif task_type == TaskType.PATTERN_TRACKING:
                pygame.draw.polygon(self.screen, self.colors['black'],
                                  [(x + 30, y + 50), (x + 50, y + 20), (x + 70, y + 50)])
            elif task_type == TaskType.READING_TASK:
                # Simple text icon
                pygame.draw.rect(self.screen, self.colors['black'], (x + 25, y + 20, 50, 8))

            # Label
            label_text = self.font_small.render(label, True, self.colors['black'])
            label_rect = label_text.get_rect(center=(x + button_width//2, y + button_height - 25))
            self.screen.blit(label_text, label_rect)

    def _draw_task_running(self):
        """Draw task running screen."""
        self.screen.fill(self.colors['white'])

        # Show "Game in Progress" message
        progress_text = self.font_large.render("Game in Progress...", True, self.colors['black'])
        text_rect = progress_text.get_rect(center=(self.screen_width//2, self.screen_height//2))
        self.screen.blit(progress_text, text_rect)

        # Animated dots
        for i in range(3):
            alpha = int(255 * (0.5 + 0.5 * np.sin(self.animation_time * 0.2 + i)))
            dot_color = (0, 0, 0, alpha) if pygame.display.get_surface().get_masks()[3] else self.colors['black']
            pygame.draw.circle(self.screen, dot_color,
                             (self.screen_width//2 - 50 + i*50, self.screen_height//2 + 100), 10)

    def _draw_results(self):
        """Draw results screen."""
        self.screen.fill(self.colors['light_green'])

        # Title
        title_text = self.font_large.render("Great Job!", True, self.colors['black'])
        title_rect = title_text.get_rect(center=(self.screen_width//2, 80))
        self.screen.blit(title_text, title_rect)

        y_offset = 150

        if self.analysis_results and 'prediction' in self.analysis_results:
            prediction = self.analysis_results['prediction']

            # Risk level with color coding
            risk_level = prediction['risk_level']
            if risk_level == 'low':
                risk_color = self.colors['green']
                risk_text = "Low Risk"
            elif risk_level == 'moderate':
                risk_color = self.colors['yellow']
                risk_text = "Moderate Risk"
            else:
                risk_color = self.colors['red']
                risk_text = "High Risk"

            # Risk level display
            risk_title = self.font_medium.render("Eye Movement Analysis:", True, self.colors['black'])
            self.screen.blit(risk_title, (100, y_offset))

            risk_display = self.font_large.render(risk_text, True, risk_color)
            self.screen.blit(risk_display, (100, y_offset + 60))

            # Probability
            prob_text = ".1f"
            prob_display = self.font_medium.render(prob_text, True, self.colors['black'])
            self.screen.blit(prob_display, (100, y_offset + 120))

            y_offset += 200

        # Task completion message
        if self.current_task_results:
            task_name = self.current_task_results.get('task_type', '').replace('_', ' ').title()
            completion_text = self.font_medium.render(f"You completed the {task_name} task!", True, self.colors['black'])
            self.screen.blit(completion_text, (100, y_offset))

        # Back button
        back_button = pygame.Rect(50, self.screen_height - 100, 200, 60)
        pygame.draw.rect(self.screen, self.colors['blue'], back_button, border_radius=10)
        pygame.draw.rect(self.screen, self.colors['black'], back_button, 2, border_radius=10)

        back_text = self.font_small.render("Play Again", True, self.colors['white'])
        back_rect = back_text.get_rect(center=back_button.center)
        self.screen.blit(back_text, back_rect)

    def _cleanup(self):
        """Clean up resources."""
        if self.eye_tracking_active:
            self.eye_tracking_active = False
            if self.gaze_thread:
                self.gaze_thread.join(timeout=1.0)

        self.eye_tracker.release()
        pygame.quit()


class EyeAnalysisDashboard:
    """
    Dashboard for displaying detailed eye movement analysis results.
    """

    def __init__(self, analysis_results: Dict, handwriting_results: Optional[Dict] = None):
        """
        Initialize analysis dashboard.

        Args:
            analysis_results (Dict): Eye movement analysis results
            handwriting_results (Dict): Handwriting analysis results (optional)
        """
        self.analysis_results = analysis_results
        self.handwriting_results = handwriting_results

        # Initialize Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((1200, 800))
        pygame.display.set_caption("Eye Movement Analysis Dashboard")
        self.clock = pygame.time.Clock()

        self.font_large = pygame.font.Font(None, 48)
        self.font_medium = pygame.font.Font(None, 36)
        self.font_small = pygame.font.Font(None, 24)

        self.colors = {
            'white': (255, 255, 255),
            'black': (0, 0, 0),
            'red': (255, 100, 100),
            'green': (100, 255, 100),
            'blue': (100, 100, 255),
            'yellow': (255, 255, 100),
            'gray': (200, 200, 200)
        }

    def display_results(self):
        """Display comprehensive analysis results."""
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

            self.screen.fill(self.colors['white'])

            # Title
            title = self.font_large.render("Eye Movement Analysis Report", True, self.colors['black'])
            self.screen.blit(title, (50, 30))

            y_offset = 100

            # Eye movement results
            if self.analysis_results and 'prediction' in self.analysis_results:
                prediction = self.analysis_results['prediction']

                # Risk assessment
                risk_title = self.font_medium.render("Dyslexia Risk Assessment:", True, self.colors['black'])
                self.screen.blit(risk_title, (50, y_offset))

                risk_level = prediction['risk_level'].upper()
                risk_color = {
                    'low': self.colors['green'],
                    'moderate': self.colors['yellow'],
                    'high': self.colors['red']
                }.get(prediction['risk_level'], self.colors['black'])

                risk_text = self.font_large.render(risk_level, True, risk_color)
                self.screen.blit(risk_text, (50, y_offset + 50))

                # Probability
                prob_text = ".1f"
                prob_display = self.font_medium.render(prob_text, True, self.colors['black'])
                self.screen.blit(prob_display, (50, y_offset + 100))

                y_offset += 180

            # Feature analysis
            if self.analysis_results and 'features' in self.analysis_results:
                features = self.analysis_results['features']

                feature_title = self.font_medium.render("Key Eye Movement Features:", True, self.colors['black'])
                self.screen.blit(feature_title, (50, y_offset))
                y_offset += 50

                # Display important features
                important_features = [
                    ('Fixation Duration', features.get('mean_fixation_duration', 0), 'seconds'),
                    ('Saccade Length', features.get('mean_saccade_length', 0), 'pixels'),
                    ('Regressions', features.get('num_regressions', 0), 'count'),
                    ('Blink Rate', features.get('blink_rate', 0), 'per minute'),
                    ('Pursuit Accuracy', features.get('pursuit_accuracy', 0), '%')
                ]

                for feature_name, value, unit in important_features:
                    if feature_name == 'Pursuit Accuracy':
                        value = value * 100  # Convert to percentage

                    feature_text = ".2f"
                    feature_display = self.font_small.render(feature_text, True, self.colors['black'])
                    self.screen.blit(feature_display, (70, y_offset))
                    y_offset += 30

                y_offset += 50

            # Combined score with handwriting
            if self.handwriting_results:
                combined_title = self.font_medium.render("Combined Analysis (Eye + Handwriting):", True, self.colors['black'])
                self.screen.blit(combined_title, (50, y_offset))

                # Simple combination logic
                eye_prob = self.analysis_results['prediction']['dyslexia_probability'] if self.analysis_results else 0
                hw_prob = self.handwriting_results.get('dyslexia_probability', 0)

                combined_prob = (eye_prob + hw_prob) / 2

                combined_text = ".1f"
                combined_display = self.font_large.render(combined_text, True, self.colors['blue'])
                self.screen.blit(combined_display, (50, y_offset + 50))

            # Instructions
            instructions = self.font_small.render("Press ESC to close", True, self.colors['gray'])
            self.screen.blit(instructions, (50, 750))

            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()


def run_eye_tracking_session():
    """
    Run a complete eye tracking session with task selection and analysis.
    """
    interface = EyeTrackingInterface()
    interface.run()


def display_analysis_dashboard(eye_results: Dict, handwriting_results: Optional[Dict] = None):
    """
    Display detailed analysis dashboard.

    Args:
        eye_results (Dict): Eye movement analysis results
        handwriting_results (Dict): Handwriting analysis results (optional)
    """
    dashboard = EyeAnalysisDashboard(eye_results, handwriting_results)
    dashboard.display_results()


if __name__ == "__main__":
    run_eye_tracking_session()