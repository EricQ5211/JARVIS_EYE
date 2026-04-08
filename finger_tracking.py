import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import os
import time
from collections import deque

# ========== 参数配置 ==========
X_data = []
y_data = []
current_gesture = None
data_saved = False

is_recording = False
dynamic_sequence = []

# ========== 初始化 MediaPipe ==========
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands_engine = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

screen_w, screen_h = pyautogui.size()
last_x, last_y = pyautogui.position()
alpha = 0.2

cap = cv2.VideoCapture(0)


print("--- 系统已启动（修复版）---")
print("操作说明：")
print("  鼠标控制：食指移动")
print("  退出：按 Q")

while cap.isOpened():
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, c = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands_engine.process(img_rgb)

    if results.multi_hand_landmarks:
        hand_lms = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)

        itip = hand_lms.landmark[8]
        pixel_x, pixel_y = int(itip.x * w), int(itip.y * h)
        target_x = int(itip.x * screen_w)
        target_y = int(itip.y * screen_h)

        curr_x = alpha * target_x + (1 - alpha) * last_x
        curr_y = alpha * target_y + (1 - alpha) * last_y
        # try:
        #     pyautogui.moveTo(int(curr_x), int(curr_y), _pause=False)9EB1-634D9EB1-634D
        # except:
        #     pass
        last_x, last_y = curr_x, curr_y

        cv2.putText(img, f"CAM:({pixel_x},{pixel_y})", (pixel_x, pixel_y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.rectangle(img, (10, 10), (320, 60), (0, 0, 0), -1)
        cv2.putText(img, f"SCREEN: {int(curr_x)}, {int(curr_y)}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


    cv2.rectangle(img, (10, h-40), (500, h-10), (0, 0, 0), -1)
    cv2.putText(img, "0:Rock 1:Paper 2:Scissors SPACE:Capture R:Dynamic P:SaveStatic Q:Quit",
                (15, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.imshow("Gesture Control + Data Collection", img)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break  # 直接退出，无需保存（已实时保存）






cap.release()
cv2.destroyAllWindows()