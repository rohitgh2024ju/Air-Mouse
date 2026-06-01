import cv2  # type: ignore
import mediapipe as mp  # type: ignore
import pyautogui  # type: ignore
import math
import time
import numpy as np  # type: ignore
import screen_brightness_control as sbc  # type: ignore
from concurrent.futures import ThreadPoolExecutor

from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
import comtypes
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# --- BACKGROUND WORKERS ---
executor = ThreadPoolExecutor(max_workers=1)

def BG_set_brightness(val):
    try:
        sbc.set_brightness(val)
    except Exception:
        pass

# --- SAFE AUDIO SYSTEM CONFIG ---
audio_enabled = False
min_vol, max_vol, volume = -65.25, 0.0, None

try:
    comtypes.CoInitialize()
    devices = AudioUtilities.GetSpeakers()
    if devices is not None:
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = cast(interface, POINTER(IAudioEndpointVolume))
        vol_range = volume.getVolumeRange()
        min_vol = vol_range[0]
        max_vol = vol_range[1]
        audio_enabled = True
except Exception as e:
    print(f"-> Audio init skipped: {e}")

# Optimize PyAutoGUI speed
pyautogui.PAUSE = 0

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2, 
    min_detection_confidence=0.6,  # Slightly dropped to speed up internal ML parsing
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
screen_width, screen_height = pyautogui.size()

# Cursor tracking variables
cloc_x, cloc_y = 0, 0
ploc_x, ploc_y = 0, 0
smoothing = 4  # Lowered smoothing to make cursor movements feel instantaneous

sensitivity = 1.5
left_clicked = False
right_clicked = False

last_volume = None
last_brightness = -1

# --- PERFORMANCE ENGINES FOR LAG REDUCTION ---
frame_count = 0
last_brightness_update_time = 0.0
brightness_cooldown = 0.15  # Limit hardware API calls to every 150ms max

# Cached hand data for frame skipping
cached_results = None

while True:
    success, frame = cap.read()
    if not success:
        break

    frame_count += 1
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --- FRAME SKIPPING CONTROLLER ---
    # Only run heavy MediaPipe machine learning on odd frames (saves 50% CPU load)
    if frame_count % 2 == 1:
        results = hands.process(rgb_frame)
        cached_results = results
    else:
        results = cached_results

    if results and results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handed_ness in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            index_tip = hand_landmarks.landmark[8]
            thumb_tip = hand_landmarks.landmark[4]
            middle_tip = hand_landmarks.landmark[12]
            index_knuckle = hand_landmarks.landmark[5]
            pinky_knuckle = hand_landmarks.landmark[17]
            wrist = hand_landmarks.landmark[0]

            hand_label = handed_ness.classification[0].label

            ix, iy = int(index_tip.x * frame_width), int(index_tip.y * frame_height)
            tx, ty = int(thumb_tip.x * frame_width), int(thumb_tip.y * frame_height)
            mx, my = int(middle_tip.x * frame_width), int(middle_tip.y * frame_height)
            kx, ky = int(index_knuckle.x * frame_width), int(index_knuckle.y * frame_height)

            current_time = time.time()

            if hand_label == "Right":
                # --- PALM NORMAL ENGINE ---
                v1 = np.array([index_knuckle.x - wrist.x, index_knuckle.y - wrist.y, index_knuckle.z - wrist.z])
                v2 = np.array([pinky_knuckle.x - wrist.x, pinky_knuckle.y - wrist.y, pinky_knuckle.z - wrist.z])
                palm_normal = np.cross(v1, v2)
                norm_mag = np.linalg.norm(palm_normal)
                palm_unit_normal_z = palm_normal[2] / norm_mag if norm_mag > 0 else 0

                absolute__unit_normal_z = abs(palm_unit_normal_z)
                clicks_allowed = 0.45 <= absolute__unit_normal_z <= 0.93

                flex_delta = ky - iy
                left_distance = math.hypot(ix - tx, iy - ty)
                right_distance = math.hypot(mx - tx, my - ty)

                scroll_mode = False
                if flex_delta > 100:
                    pyautogui.scroll(int((flex_delta - 100) * 0.5) + 10)
                    scroll_mode = True
                elif flex_delta < 20:
                    pyautogui.scroll(-int((20 - flex_delta) * 0.5) - 10)
                    scroll_mode = True

                if left_distance < 30 and clicks_allowed:
                    if not left_clicked:
                        pyautogui.click()
                        left_clicked = True
                else:
                    if left_distance >= 30 or not clicks_allowed:
                        left_clicked = False

                if right_distance < 30 and clicks_allowed:
                    if not right_clicked:
                        pyautogui.click(button="right")
                        right_clicked = True
                else:
                    if right_distance >= 30 or not clicks_allowed:
                        right_clicked = False

                # --- MOUSE ENGINE ---
                if not scroll_mode:
                    screen_x = int(((ix / frame_width) * screen_width) * sensitivity)
                    screen_y = int(((iy / frame_height) * screen_height) * sensitivity)
                    screen_x = max(0, min(screen_x, screen_width - 1))
                    screen_y = max(0, min(screen_y, screen_height - 1))

                    cloc_x = ploc_x + (screen_x - ploc_x) / smoothing
                    cloc_y = ploc_y + (screen_y - ploc_y) / smoothing
                    pyautogui.moveTo(cloc_x, cloc_y)
                    ploc_x, ploc_y = cloc_x, cloc_y

                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                hud_color_right = (0, 255, 0) if clicks_allowed else (0, 0, 255)
                cv2.putText(frame, f"Normal Z: {palm_unit_normal_z:.2f}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color_right, 2)
                cv2.circle(frame, (ix, iy), 5, (0, 255, 0), cv2.FILLED)
                cv2.circle(frame, (tx, ty), 5, (255, 0, 0), cv2.FILLED)

            elif hand_label == "Left":
                v1 = np.array([index_knuckle.x - wrist.x, index_knuckle.y - wrist.y, index_knuckle.z - wrist.z])
                v2 = np.array([pinky_knuckle.x - wrist.x, pinky_knuckle.y - wrist.y, pinky_knuckle.z - wrist.z])
                palm_normal = np.cross(v1, v2)
                norm_mag = np.linalg.norm(palm_normal)
                palm_unit_normal_z = palm_normal[2] / norm_mag if norm_mag > 0 else 0
                control_allowed = 0.45 <= abs(palm_unit_normal_z) <= 0.93

                vol_per = 0
                new_brightness = last_brightness if last_brightness != -1 else 50

                if control_allowed:
                    # --- VOLUME CONTROL ---
                    vol_dist = math.hypot(tx - kx, ty - ky)
                    vol_per = np.clip(np.interp(vol_dist, [25, 130], [0, 100]), 0, 100)
                    vol_scalar = np.interp(vol_dist, [25, 130], [min_vol, max_vol])

                    if audio_enabled and volume is not None:
                        if last_volume is None or abs(vol_scalar - last_volume) > 1.5:
                            volume.SetMasterVolumeLevel(vol_scalar, None)
                            last_volume = vol_scalar

                    # --- TIMED BRIGHTNESS CONTROL ---
                    bright_per = np.clip(np.interp(index_knuckle.y, [0.2, 0.8], [100, 0]), 0, 100)
                    new_brightness = int(bright_per)

                    # TIME GATE: Only hit monitor hardware if 150ms has passed since last update
                    if abs(new_brightness - last_brightness) >= 5:
                        if (current_time - last_brightness_update_time) > brightness_cooldown:
                            executor.submit(BG_set_brightness, new_brightness)
                            last_brightness = new_brightness
                            last_brightness_update_time = current_time

                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                hud_color_left = (0, 255, 0) if control_allowed else (0, 0, 255)
                cv2.putText(frame, f"Vol: {int(vol_per)}% | Bright: {new_brightness}%", (30, frame_height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color_left, 2)
                cv2.circle(frame, (tx, ty), 5, (255, 0, 0), cv2.FILLED)

    cv2.imshow("original window", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
executor.shutdown()