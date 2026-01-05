import cv2
import numpy as np
import math

# ✅ Correct MediaPipe imports (IMPORTANT)
from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_draw

# -------------------------------
# Webcam setup
# -------------------------------
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# -------------------------------
# MediaPipe Hands setup
# -------------------------------
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# -------------------------------
# Canvas
# -------------------------------
canvas = np.zeros((720, 1280, 3), dtype=np.uint8)

# -------------------------------
# Drawing settings
# -------------------------------
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]
color_index = 0
draw_color = colors[color_index]
brush_thickness = 7

xp, yp = 0, 0

# -------------------------------
# Finger detection function
# -------------------------------
def fingers_up(lm):
    fingers = []

    # Thumb
    fingers.append(lm[4][0] < lm[3][0])
    # Index
    fingers.append(lm[8][1] < lm[6][1])
    # Middle
    fingers.append(lm[12][1] < lm[10][1])
    # Ring
    fingers.append(lm[16][1] < lm[14][1])
    # Pinky
    fingers.append(lm[20][1] < lm[18][1])

    return fingers

# -------------------------------
# Main loop
# -------------------------------
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            lm_list = []

            for id, lm in enumerate(hand.landmark):
                h, w, _ = frame.shape
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            fingers = fingers_up(lm_list)
            x1, y1 = lm_list[8]  # index fingertip

            # ✏️ Draw (Index finger only)
            if fingers[1] and not fingers[2]:
                if xp == 0 and yp == 0:
                    xp, yp = x1, y1
                cv2.line(canvas, (xp, yp), (x1, y1), draw_color, brush_thickness)
                xp, yp = x1, y1

            # ✋ Pause (Index + Middle)
            elif fingers[1] and fingers[2]:
                xp, yp = 0, 0

            # 🧼 Clear canvas (All fingers)
            elif all(fingers):
                canvas = np.zeros((720, 1280, 3), dtype=np.uint8)

            # 🎨 Change color (Thumb + Index close)
            dist = math.hypot(
                lm_list[4][0] - lm_list[8][0],
                lm_list[4][1] - lm_list[8][1]
            )
            if dist < 40:
                color_index = (color_index + 1) % len(colors)
                draw_color = colors[color_index]
                cv2.waitKey(300)

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

    # Overlay canvas
    frame = cv2.add(frame, canvas)

    cv2.imshow("Air Canvas", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# Cleanup
# -------------------------------
cap.release()
cv2.destroyAllWindows()
