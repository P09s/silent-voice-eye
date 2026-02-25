import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os
import time
import math

# --- 1. BOOTSTRAP: Auto-Download Hand Landmarker Model ---
model_path = "hand_landmarker.task"
url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

if not os.path.exists(model_path):
    print("Downloading MediaPipe Hand Model... (Just a few seconds)")
    opener = urllib.request.build_opener()
    opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
    urllib.request.install_opener(opener)
    urllib.request.urlretrieve(url, model_path)

# --- 2. INITIALIZE TASKS API FOR HANDS ---
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2, # Can track both hands simultaneously 
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

# --- 3. HARDWARE & AUDIO SETUP ---
cap = cv2.VideoCapture(0)
last_spoken_time = 0
cooldown = 2 # Lower cooldown for faster sign translation
last_sign = ""
start_time = time.time()

print("Sign Language Engine Booted. Press 'q' to safely quit.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # Format for MediaPipe
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    frame_timestamp_ms = int((time.time() - start_time) * 1000)

    # Push to AI
    results = detector.detect_for_video(mp_image, frame_timestamp_ms)
    current_sign = None

    # --- 4. ANALYZE FINGER GEOMETRY (EXPANDED ASL DICTIONARY) ---
    if results.hand_landmarks and len(results.hand_landmarks) > 0:
        hand_landmarks = results.hand_landmarks[0]
        
        # Draw the joints
        h, w, _ = frame.shape
        for lm in hand_landmarks:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (255, 0, 255), -1)

        def calc_dist(p1_idx, p2_idx):
            p1 = hand_landmarks[p1_idx]
            p2 = hand_landmarks[p2_idx]
            return math.sqrt((p2.x - p1.x)**2 + (p2.y - p1.y)**2)

        # 1. Vertical Finger States (Are they extended?)
        index_up = hand_landmarks[8].y < hand_landmarks[6].y
        middle_up = hand_landmarks[12].y < hand_landmarks[10].y
        ring_up = hand_landmarks[16].y < hand_landmarks[14].y
        pinky_up = hand_landmarks[20].y < hand_landmarks[18].y

        # 2. Thumb States (X-Axis & Proximity)
        # Is the thumb folded across the palm? (Tip closer to pinky base than index base)
        thumb_folded = calc_dist(4, 17) < calc_dist(4, 5)
        # Is the thumb sticking out to the side? (Tip further from index base than the knuckle is)
        thumb_out = calc_dist(4, 5) > calc_dist(3, 5)
        # Are the thumb and index touching? (For the letter F)
        thumb_index_touching = calc_dist(4, 8) < 0.05
        # Are index and middle fingers separated? (For V vs U)
        fingers_spread = calc_dist(8, 12) > 0.05

        # 3. The Expanded ASL Dictionary
        current_sign = None

        if not index_up and not middle_up and not ring_up and not pinky_up:
            if thumb_out:
                current_sign = "A"
        elif index_up and middle_up and ring_up and pinky_up:
            if thumb_folded:
                current_sign = "B"
        elif index_up and not middle_up and not ring_up and not pinky_up:
            if thumb_folded:
                current_sign = "D"
            elif thumb_out:
                current_sign = "L"
        elif not index_up and middle_up and ring_up and pinky_up:
            if thumb_index_touching:
                current_sign = "F"
        elif not index_up and not middle_up and not ring_up and pinky_up:
            if thumb_folded or not thumb_out:
                current_sign = "I"
            elif thumb_out:
                current_sign = "Y"
        elif index_up and middle_up and not ring_up and not pinky_up:
            if fingers_spread:
                current_sign = "V"
        elif index_up and middle_up and ring_up and not pinky_up:
            current_sign = "W"

    # --- 5. AUDIO ENGINE ---
    if current_sign:
        cv2.putText(frame, f"SIGN: {current_sign.upper()}", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
        
        current_time = time.time()
        
        # Trigger audio if a new sign is made, or if holding the same sign past cooldown
        if (current_time - last_spoken_time > cooldown) or (current_sign != last_sign):
            os.system(f"say '{current_sign}' &")
            last_spoken_time = current_time
            last_sign = current_sign

    cv2.imshow("Sign Language Tracker", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()