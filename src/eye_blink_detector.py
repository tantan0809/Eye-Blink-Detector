import cv2
import mediapipe as mp
import math
import time
from collections import deque
import pygame

pygame.mixer.init()
pygame.mixer.music.load("alarm.mp3")

def calculate_pixel_distance(point1, point2, width, height):
    """Calculate pixel distance between two normalized (0-1) landmarks."""
    return math.hypot((point1.x - point2.x) * width, (point1.y - point2.y) * height)

def calculate_eye_aspect_ratio(landmarks, eye_indices, width, height):
    """
    Calculate Eye Aspect Ratio (EAR) from 6 eye landmarks.
    EAR = (d(p2,p6) + d(p3,p5)) / (2 * d(p1,p4))
    - p1, p4: eye corners (horizontal)
    - p2-p6, p3-p5: symmetric vertical pairs
    """
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_indices]

    vertical_dist1 = calculate_pixel_distance(p2, p6, width, height)
    vertical_dist2 = calculate_pixel_distance(p3, p5, width, height)
    horizontal_dist = calculate_pixel_distance(p1, p4, width, height)

    if horizontal_dist != 0:
        return (vertical_dist1 + vertical_dist2) / (2.0 * horizontal_dist)
    return 0.0

def play_alarm():
    """Play alarm sound if not already playing."""
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.play()

def main():
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # 6-point eye landmarks from MediaPipe Face Mesh
    LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]

    video_capture = cv2.VideoCapture(0)

    # Configuration
    EAR_THRESHOLD = 0.2     # EAR threshold (auto-updated after calibration)
    ALARM_TIME = 1.0        # Eyes closed > 1s → alarm
    CALIB_TIME = 2.0        # Initial calibration duration

    # State
    total_blinks = 0
    eye_close_start_time = None
    alarm_on = False
    ear_history = deque(maxlen=5)  # Moving average of 5 samples to reduce noise

    # Calibration
    is_calibrating = True
    calibration_start_time = time.time()
    calibration_samples = []

    print("Starting drowsiness detection system (MediaPipe)...")

    while video_capture.isOpened():
        ret, frame = video_capture.read()
        if not ret:
            print("Cannot read video stream from webcam.")
            break

        frame = cv2.flip(frame, 1)  # Mirror flip
        frame_height, frame_width, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            left_ear = calculate_eye_aspect_ratio(landmarks, LEFT_EYE_INDICES, frame_width, frame_height)
            right_ear = calculate_eye_aspect_ratio(landmarks, RIGHT_EYE_INDICES, frame_width, frame_height)
            avg_ear = (left_ear + right_ear) / 2.0

            ear_history.append(avg_ear)
            smoothed_ear = sum(ear_history) / len(ear_history)

            # Calibration: measure open-eye EAR for the first few seconds
            if is_calibrating:
                calibration_samples.append(smoothed_ear)
                cv2.putText(frame, "Calibrating (Keep eyes open)...", (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                if time.time() - calibration_start_time > CALIB_TIME:
                    # Threshold = 75% of average open-eye EAR
                    EAR_THRESHOLD = 0.75 * (sum(calibration_samples) / len(calibration_samples))
                    is_calibrating = False
                    print(f"Calibration done. EAR threshold: {EAR_THRESHOLD:.2f}")

            else:
                # Detect eye closure & blinks
                if smoothed_ear < EAR_THRESHOLD:
                    if eye_close_start_time is None:
                        eye_close_start_time = time.time()
                    elif time.time() - eye_close_start_time > ALARM_TIME:
                        alarm_on = True
                else:
                    # Eyes reopened → check if blink or drowsiness
                    if eye_close_start_time is not None:
                        if time.time() - eye_close_start_time < ALARM_TIME:
                            total_blinks += 1
                    eye_close_start_time = None
                    alarm_on = False

            if alarm_on:
                play_alarm()
            else:
                pygame.mixer.music.stop()

            # Display info
            cv2.putText(frame, f"EAR: {smoothed_ear:.2f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.putText(frame, f"Blinks: {total_blinks}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            if alarm_on:
                cv2.putText(frame, "CANH BAO: BUON NGU!", (100, 250),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                cv2.rectangle(frame, (0, 0), (frame_width, frame_height), (0, 0, 255), 8)

        else:
            cv2.putText(frame, "KHONG THAY KHUON MAT", (100, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Drowsiness Detector - Clean Version", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()