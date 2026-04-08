import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import os
import time
from collections import deque

# ========== 参数配置 ==========
STATIC_SAVE_DIR = "static_gestures"   # 静态手势保存根目录（改为独立文件保存）
SEQUENCE_LEN = 30  # 这个变量在本代码中未使用（原用于动态，可保留）

GESTURE_MAP = {ord('0'): 'rock', ord('1'): 'paper', ord('2'): 'scissors'}
current_gesture = None   # 当前选中的手势名称（不再使用GESTURE_LABEL和列表）

# 移除原有的 X_data, y_data, data_saved 等内存列表
# X_data = []
# y_data = []
# data_saved = False

# 动态录制相关（原代码中有，但未使用，保留不影响）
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

def extract_landmarks(hand_landmarks):
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.append(lm.x)
        landmarks.append(lm.y)
    return np.array(landmarks)

# ========== 新增：独立文件保存函数 ==========
def get_next_sample_path(gesture_name):
    """返回下一个可用的样本文件路径（自动编号）"""
    gesture_dir = os.path.join(STATIC_SAVE_DIR, gesture_name)
    os.makedirs(gesture_dir, exist_ok=True)
    existing = [f for f in os.listdir(gesture_dir) if f.endswith('.npy')]
    next_id = len(existing) + 1
    filename = f"sample_{next_id:03d}.npy"
    return os.path.join(gesture_dir, filename)

def save_static_sample(landmarks, gesture_name):
    """保存单帧静态手势样本到独立文件"""
    if landmarks is None or gesture_name is None:
        print("无法保存：数据无效")
        return False
    filepath = get_next_sample_path(gesture_name)
    np.save(filepath, landmarks)
    print(f"静态样本已保存: {filepath}")
    return True

def get_sample_count(gesture_name):
    """获取指定手势已采集的样本数量（用于屏幕显示）"""
    gesture_dir = os.path.join(STATIC_SAVE_DIR, gesture_name)
    if not os.path.exists(gesture_dir):
        return 0
    return len([f for f in os.listdir(gesture_dir) if f.endswith('.npy')])

# ========== 移除原来的 save_static_data 函数 ==========

print("--- 系统已启动（独立文件保存版）---")
print("操作说明：")
print("  鼠标控制：食指移动")
print("  静态采集：按 0/1/2 选择手势，按 SPACE 保存当前帧（独立文件，自动编号）")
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
        last_x, last_y = curr_x, curr_y

        cv2.putText(img, f"CAM:({pixel_x},{pixel_y})", (pixel_x, pixel_y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.rectangle(img, (10, 10), (320, 60), (0, 0, 0), -1)
        cv2.putText(img, f"SCREEN: {int(curr_x)}, {int(curr_y)}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # 静态采集显示（改为读取文件夹内实际文件数）
        if current_gesture is not None:
            sample_count = get_sample_count(current_gesture)
            cv2.rectangle(img, (10, 70), (350, 110), (0, 0, 0), -1)
            cv2.putText(img, f"Static: {current_gesture} ({sample_count} samples)",
                        (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        else:
            cv2.rectangle(img, (10, 70), (350, 110), (0, 0, 0), -1)
            cv2.putText(img, "No static gesture selected (0/1/2)", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv2.rectangle(img, (10, h-40), (500, h-10), (0, 0, 0), -1)
    cv2.putText(img, "0:Rock 1:Paper 2:Scissors  SPACE:Capture  Q:Quit",
                (15, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.imshow("Gesture Control + Data Collection", img)

    key = cv2.waitKey(1) & 0xFF

    if key in GESTURE_MAP:
        current_gesture = GESTURE_MAP[key]
        print(f"静态采集手势已切换为: {current_gesture}")

    elif key == ord(' '):
        if results.multi_hand_landmarks and current_gesture is not None:
            hand_lms = results.multi_hand_landmarks[0]
            landmarks_42 = extract_landmarks(hand_lms)
            # 改为直接保存独立文件
            save_static_sample(landmarks_42, current_gesture)
        else:
            print("无法采集：未检测到手或未选择手势")

    # 移除原来的 P 键保存逻辑（因为已实时保存）
    # elif key == ord('p'):
    #     save_static_data()

    elif key == ord('q'):
        break  # 直接退出，无需保存（已实时保存）

cap.release()
cv2.destroyAllWindows()