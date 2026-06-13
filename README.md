# Eye Blink Detector

## Project Overview
A real-time drowsiness detection system that monitors eye blink patterns through a webcam using MediaPipe Face Mesh. When prolonged eye closure is detected, an audible alarm is triggered to alert the user. This project was developed to study computer vision applications in driver safety and fatigue monitoring.

---

## Key Features

*   **Face Mesh Tracking**: Utilizes MediaPipe Face Mesh to detect 468 facial landmarks in real-time.
*   **Eye Aspect Ratio (EAR)**: Calculates the ratio between vertical and horizontal eye distances to determine eye openness:
    $$EAR = \frac{d(p_2, p_6) + d(p_3, p_5)}{2 \times d(p_1, p_4)}$$
*   **Auto-Calibration**: Automatically calibrates the EAR threshold during the first 2 seconds by measuring the user's natural open-eye baseline.
*   **Signal Smoothing**: Applies a moving average filter (window size = 5) to reduce noise and false detections.
*   **Drowsiness Alarm**: Plays an audio alarm when eyes remain closed for more than 1 second.
*   **Blink Counter**: Tracks the total number of detected blinks during the session.

---

## Installation

```bash
# Navigate to project folder
cd eye_blink_detector

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

Run the application:
```bash
python src/eye_blink_detector.py
```
*Press **`q`** to quit the application.*

> **Note:** Make sure your webcam is connected and accessible. The alarm sound file (`alarm.mp3`) must be located in the `src/` directory.

---

## Tech Stack & Algorithms

*   **Python**: Core programming language.
*   **OpenCV**: Real-time video stream processing and UI annotation.
*   **MediaPipe Face Mesh**: Deep learning facial landmark detection (468 points).
*   **Pygame**: Audio playback for the drowsiness alarm.
*   **EAR Algorithm**: Eye Aspect Ratio calculation based on Soukupová & Čech (2016).
*   **Moving Average Filter**: Smooths EAR values over 5 frames to reduce noise.
