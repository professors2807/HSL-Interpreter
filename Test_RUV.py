import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

# ===================== SETTINGS =====================
MAIN_MODEL_PATH = "Model\landmark_mlp_model_dropZ.h5"       # Your main A-Z model
RUV_MODEL_PATH = "Model\mlp_model_RUV.h5"    # RUV disambiguation model
MAIN_LABELS_PATH = "Model\label_classes.npy"
RUV_LABELS_PATH = "Model\label_classes_RUV.npy"

SMOOTHING = 0.5
LANDMARK_COLOR = (0, 255, 0)
LANDMARK_RADIUS = 4

# ===================== LOAD MODELS =====================
main_model = load_model(MAIN_MODEL_PATH)
main_labels = np.load(MAIN_LABELS_PATH, allow_pickle=True)

ruv_model = load_model(RUV_MODEL_PATH)
ruv_labels = np.load(RUV_LABELS_PATH, allow_pickle=True)

# ===================== MEDIA PIPE SETUP =====================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
prev_landmarks = {}

print("[INFO] Press 'ESC' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    black_bg = np.zeros_like(frame)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    prediction_text = ""

    if result.multi_hand_landmarks:
        for hand_idx, hand_landmarks in enumerate(result.multi_hand_landmarks):
            # Convert landmarks to numpy array
            landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])

            # Smooth landmarks
            if hand_idx in prev_landmarks:
                landmarks = SMOOTHING * prev_landmarks[hand_idx] + (1 - SMOOTHING) * landmarks
            prev_landmarks[hand_idx] = landmarks

            # Draw landmarks on black background
            for x, y, _ in landmarks:
                cv2.circle(black_bg, (int(x*w), int(y*h)), LANDMARK_RADIUS, LANDMARK_COLOR, -1)

            # ===================== PREDICTION =====================
            # Main model expects 21*2
            input_main = landmarks[:, :2].flatten()[np.newaxis, :]  # 21x2 -> 42
            main_pred_idx = np.argmax(main_model.predict(input_main, verbose=0))
            main_pred_label = main_labels[main_pred_idx]

            # If main prediction is R/U/V, use RUV model
            if main_pred_label in ['R', 'U', 'V']:
                # RUV model uses 21x3
                input_ruv = landmarks.flatten()[np.newaxis, :]  # 21x3 -> 63
                ruv_pred_idx = np.argmax(ruv_model.predict(input_ruv, verbose=0))
                final_label = ruv_labels[ruv_pred_idx]
                prediction_text = f"RUV model: {final_label}"
            else:
                prediction_text = f"Main model: {main_pred_label}"

    # Show black background with landmarks
    cv2.putText(frame, prediction_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("Hand Landmarks (Black BG)", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
