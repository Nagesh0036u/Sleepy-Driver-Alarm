import cv2
import mediapipe as mp
import time
from scipy.spatial import distance as dist
import pygame

# Initialize the alarm sound
pygame.mixer.init()
# Make sure you have an audio file named 'alarm.wav' in your Sleepy_Driver folder
pygame.mixer.music.load('alarm.wav') 

# Constants for our sleepy logic
EAR_THRESHOLD = 0.25      # If EAR is below this, eyes are considered closed
SLEEP_TIME_LIMIT = 2.0    # Seconds eyes can be closed before the alarm triggers

# MediaPipe setup for Face Mesh (finding facial landmarks)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Landmark indices for the eyes based on MediaPipe's map
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def calculate_ear(eye_points):
    """Calculates the Eye Aspect Ratio (EAR)"""
    # Vertical distances
    A = dist.euclidean(eye_points[1], eye_points[5])
    B = dist.euclidean(eye_points[2], eye_points[4])
    # Horizontal distance
    C = dist.euclidean(eye_points[0], eye_points[3])
    
    # EAR formula
    ear = (A + B) / (2.0 * C)
    return ear

# Start the webcam
cap = cv2.VideoCapture(0)

eyes_closed_start_time = None
alarm_on = False

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Flip the frame horizontally for a selfie-view display
    frame = cv2.flip(frame, 1)
    # Convert image to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape
            
            # Extract left and right eye coordinates
            left_eye_pts = [(int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)) for i in LEFT_EYE]
            right_eye_pts = [(int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)) for i in RIGHT_EYE]

            # Calculate EAR for both eyes and average them
            left_ear = calculate_ear(left_eye_pts)
            right_ear = calculate_ear(right_eye_pts)
            avg_ear = (left_ear + right_ear) / 2.0

            # Draw eye contours for visual effect during demo
            for pt in left_eye_pts + right_eye_pts:
                cv2.circle(frame, pt, 2, (0, 255, 0), -1)

            # --- THE SLEEPY LOGIC ---
            if avg_ear < EAR_THRESHOLD:
                if eyes_closed_start_time is None:
                    eyes_closed_start_time = time.time() # Start the timer
                
                # Check how long eyes have been closed
                time_closed = time.time() - eyes_closed_start_time
                
                if time_closed >= SLEEP_TIME_LIMIT:
                    if not alarm_on:
                        pygame.mixer.music.play(-1) # Play alarm on loop
                        alarm_on = True
                    cv2.putText(frame, "DROWSINESS ALERT!", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            else:
                # Eyes are open, reset everything
                eyes_closed_start_time = None
                if alarm_on:
                    pygame.mixer.music.stop()
                    alarm_on = False
                cv2.putText(frame, f"EAR: {avg_ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Show the live feed
    cv2.imshow("Drowsiness Detector", frame)

    # Press 'q' to quit
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()