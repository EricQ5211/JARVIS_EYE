import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import os


# ========== 参数配置 ==========
SEQUENCE_LEN = 30                # 录制帧数
DYNAMIC_SAVE_DIR = "dynamic_gestures"

# 动态手势类型映射（按数字键选择）
DYNAMIC_GESTURES = {
    ord('1'): "swipe_left",
    ord('2'): "swipe_right",
    ord('3'): "circle",
    ord('4'): "wave"
}
current_dynamic_gesture = None   # 当前选中的动态手势名称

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

def get_next_sample_path(gesture_name):
    """返回下一个可用的样本文件路径（自动编号）"""
    gesture_dir = os.path.join(DYNAMIC_SAVE_DIR, gesture_name)
    os.makedirs(gesture_dir, exist_ok=True)
    # 统计已有 .npy 文件数量
    existing = [f for f in os.listdir(gesture_dir) if f.endswith('.npy')]
    next_id = len(existing) + 1
    filename = f"sample_{next_id:03d}.npy"
    return os.path.join(gesture_dir, filename)

def save_dynamic_sequence(sequence, gesture_name):
    """保存动态序列到对应手势子文件夹"""
    if len(sequence) == 0:
        print("无数据，不保存")
        return
    filepath = get_next_sample_path(gesture_name)
    np.save(filepath, np.array(sequence))
    print(f"动态手势已保存: {filepath} (帧数: {len(sequence)})")

print("--- 系统已启动（手势分类录制版）---")
print("操作说明：")
print("  1: 选择手势 swipe_left")
print("  2: 选择手势 swipe_right")
print("  3: 选择手势 circle")
print("  4: 选择手势 wave")
print("  R: 开始/停止录制（需先选择手势）")
print("  Q: 退出")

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

        # 鼠标控制（食指尖）
        itip = hand_lms.landmark[8]
        pixel_x, pixel_y = int(itip.x * w), int(itip.y * h)
        target_x = int(itip.x * screen_w)
        target_y = int(itip.y * screen_h)

        curr_x = alpha * target_x + (1 - alpha) * last_x
        curr_y = alpha * target_y + (1 - alpha) * last_y
        last_x, last_y = curr_x, curr_y

        # 显示光标坐标
        cv2.putText(img, f"CAM:({pixel_x},{pixel_y})", (pixel_x, pixel_y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.rectangle(img, (10, 10), (320, 60), (0, 0, 0), -1)
        cv2.putText(img, f"SCREEN: {int(curr_x)}, {int(curr_y)}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # 显示当前选中的动态手势
        if current_dynamic_gesture:
            cv2.rectangle(img, (10, 70), (350, 110), (0, 0, 0), -1)
            cv2.putText(img, f"Selected: {current_dynamic_gesture}", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            cv2.rectangle(img, (10, 70), (350, 110), (0, 0, 0), -1)
            cv2.putText(img, "No gesture selected (1-4)", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # 动态录制逻辑
        if is_recording:
            landmarks_42 = extract_landmarks(hand_lms)
            dynamic_sequence.append(landmarks_42)
            progress = len(dynamic_sequence)
            cv2.rectangle(img, (10, h-100), (350, h-50), (0, 0, 0), -1)
            cv2.putText(img, f"Recording: {progress}/{SEQUENCE_LEN}",
                        (15, h-60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            if progress >= SEQUENCE_LEN:
                is_recording = False
                if current_dynamic_gesture:
                    save_dynamic_sequence(dynamic_sequence, current_dynamic_gesture)
                else:
                    print("未选择手势，数据丢失！")
                dynamic_sequence = []
        else:
            cv2.rectangle(img, (10, h-100), (350, h-50), (0, 0, 0), -1)
            cv2.putText(img, "Press R to start recording", (15, h-60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    else:
        # 手部丢失时取消录制
        if is_recording:
            print("手部丢失，动态录制已取消")
            is_recording = False
            dynamic_sequence = []

    # 底部提示栏
    cv2.rectangle(img, (10, h-40), (500, h-10), (0, 0, 0), -1)
    cv2.putText(img, "1:left 2:right 3:circle 4:wave  R:record  Q:quit",
                (15, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.imshow("Gesture Data Collection", img)

    key = cv2.waitKey(1) & 0xFF

    # 选择动态手势类型
    if key in DYNAMIC_GESTURES:
        current_dynamic_gesture = DYNAMIC_GESTURES[key]
        print(f"已选择动态手势: {current_dynamic_gesture}")

    # 录制控制
    elif key == ord('r'):
        if not is_recording:
            if current_dynamic_gesture is None:
                print("请先按数字键 1-4 选择手势类型")
            elif not results.multi_hand_landmarks:
                print("无法开始录制：未检测到手")
            else:
                is_recording = True
                dynamic_sequence = []
                print(f"开始录制动态手势: {current_dynamic_gesture} ...")
        else:
            # 手动停止录制
            is_recording = False
            if len(dynamic_sequence) > 0 and current_dynamic_gesture:
                save_dynamic_sequence(dynamic_sequence, current_dynamic_gesture)
            elif len(dynamic_sequence) == 0:
                print("录制已取消（无有效数据）")
            dynamic_sequence = []

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()