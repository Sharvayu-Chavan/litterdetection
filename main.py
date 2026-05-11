import cv2
import mediapipe as mp
import time
import numpy as np

# Setup Mediapipe Tasks
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = r'D:\litter_detector\pose_landmarker_lite.task' 

#  results so we can draw them in the main thread
latest_result = None

def result_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=result_callback
)

# Initialize Video Capture
cap = cv2.VideoCapture(0)

with PoseLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp = int(time.time() * 1000)

        # Send frame to detector
        landmarker.detect_async(mp_image, timestamp)

        if latest_result and latest_result.pose_landmarks:
            # Example: Print the coordinates of the right wrist (Index 16)
            # This is key for your "littering" logic later!
            for landmarks in latest_result.pose_landmarks:
                wrist = landmarks[16]
                cv2.putText(frame, f"Wrist Y: {wrist.y:.2f}", (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Litter Monitor - Pose Tracking', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()