import cv2
import numpy as np
import time
from .eye_tracking import EyeTracker

class MovingDotTask:
    def __init__(self, screen_width=1280, screen_height=720, dot_radius=30, speed=8):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.dot_radius = dot_radius
        self.speed = speed
        self.dot_x = dot_radius
        self.dot_y = screen_height // 2
        self.eye_tracker = EyeTracker()
        self.data = []  # [timestamp, gaze_x, gaze_y, dot_x, dot_y]
        self.running = False

    def normalize(self, x, y):
        return x / self.screen_width, y / self.screen_height

    def run(self):
        if not self.eye_tracker.initialize_camera():
            print("Camera initialization failed.")
            return

        self.running = True
        self.dot_x = self.dot_radius
        self.dot_y = self.screen_height // 2
        start_time = time.time()

        while self.running:
            # Move dot horizontally
            self.dot_x += self.speed
            if self.dot_x > self.screen_width - self.dot_radius:
                self.dot_x = self.dot_radius  # Restart from left

            # Get webcam frame and gaze
            success, frame = self.eye_tracker.get_frame()
            if not success or frame is None:
                continue

            ok, landmarks = self.eye_tracker.detect_face_landmarks(frame)
            if ok and landmarks is not None:
                # Use average eye center as gaze
                eyes = landmarks['landmarks'][1:] if len(landmarks['landmarks']) > 1 else [landmarks['landmarks'][0]]
                gaze_x = np.mean([e[0] for e in eyes])
                gaze_y = np.mean([e[1] for e in eyes])
                gaze_x_norm, gaze_y_norm = self.normalize(gaze_x, gaze_y)
            else:
                gaze_x_norm, gaze_y_norm = 0.5, 0.5  # fallback

            dot_x_norm, dot_y_norm = self.normalize(self.dot_x, self.dot_y)
            timestamp = time.time() - start_time

            # Calculate tracking error
            error = np.sqrt((gaze_x_norm - dot_x_norm) ** 2 + (gaze_y_norm - dot_y_norm) ** 2)

            # Store data
            self.data.append([timestamp, gaze_x_norm, gaze_y_norm, dot_x_norm, dot_y_norm])

            # Visualization
            vis = np.ones((self.screen_height, self.screen_width, 3), dtype=np.uint8) * 255
            # Draw moving dot (blue)
            cv2.circle(vis, (int(self.dot_x), int(self.dot_y)), self.dot_radius, (255, 0, 0), -1)
            # Draw gaze (green)
            gaze_px = int(gaze_x_norm * self.screen_width)
            gaze_py = int(gaze_y_norm * self.screen_height)
            cv2.circle(vis, (gaze_px, gaze_py), self.dot_radius // 2, (0, 255, 0), -1)
            # Show error
            cv2.putText(vis, f"Tracking Error: {error:.3f}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

            cv2.imshow("Moving Dot Eye Tracking", vis)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
                self.running = False

        self.eye_tracker.release()
        cv2.destroyAllWindows()

    def get_data(self):
        return self.data
