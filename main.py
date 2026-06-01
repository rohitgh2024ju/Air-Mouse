import cv2  # type: ignore
import mediapipe as mp  # type: ignore
import pyautogui  # type: ignore
import math
import numpy as np  # type: ignore

# Optimize FPS by removing PyAutoGUI's default pause delay
pyautogui.PAUSE = 0

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# Get camera dimensions (2D only)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Get monitor dimensions (2D only)
screen_width, screen_height = pyautogui.size()

# Variables for tracking and smoothing cursor movement
cloc_x, cloc_y = 0, 0
ploc_x, ploc_y = 0, 0
smoothing = 7

# Sensitivity Multiplier
sensitivity = 1.5

# State machine gate for single clicking
left_clicked = False
right_clicked = False

while True:
    success, frame = cap.read()
    if not success:
        break

    # Mirror the frame
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks, handed_ness in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            # Track Index Tip (8), Thumb Tip (4), Index Knuckle (5), and Middle Tip (12)
            index_tip = hand_landmarks.landmark[8]
            thumb_tip = hand_landmarks.landmark[4]
            middle_tip = hand_landmarks.landmark[12]

            index_knuckle = hand_landmarks.landmark[5]
            pinky_knuckle = hand_landmarks.landmark[17]
            wrist = hand_landmarks.landmark[0]

            hand_label = handed_ness.classification[0].label

            # for right hand ONLY-
            if hand_label == "Right" or hand_label == "Left":
                # --- PALM NORMAL ENGINE ---
                v1 = np.array(
                    [
                        index_knuckle.x - wrist.x,
                        index_knuckle.y - wrist.y,
                        index_knuckle.z - wrist.z,
                    ]
                )
                v2 = np.array(
                    [
                        pinky_knuckle.x - wrist.x,
                        pinky_knuckle.y - wrist.y,
                        pinky_knuckle.z - wrist.z,
                    ]
                )

                palm_normal = np.cross(v1, v2)  # -1: perpendicular, 0: sideways
                palm_unit_normal = palm_normal / np.linalg.norm(palm_normal)

                palm_unit_normal_z = palm_unit_normal[2]

                # Use abs() to ignore the positive/negative direction
                absolute__unit_normal_z = abs(palm_unit_normal_z)

                # Allow clicks within a comfortable, stable orientation window
                clicks_allowed = 0.45 <= absolute__unit_normal_z <= 0.93

                # Convert normalized coordinates to actual webcam pixels
                ix = int(index_tip.x * frame_width)
                iy = int(index_tip.y * frame_height)

                tx = int(thumb_tip.x * frame_width)
                ty = int(thumb_tip.y * frame_height)

                mx = int(middle_tip.x * frame_width)
                my = int(middle_tip.y * frame_height)

                kx = int(index_knuckle.x * frame_width)
                ky = int(index_knuckle.y * frame_height)

                flex_delta = ky - iy

                # Left Click: Thumb + Index | Right Click: Thumb + Middle
                left_distance = math.hypot(ix - tx, iy - ty)
                right_distance = math.hypot(mx - tx, my - ty)

                scroll_mode = False

                # --- DYNAMIC SCROLL ENGINE ---
                if flex_delta > 100:
                    speed = int((flex_delta - 100) * 0.5) + 10
                    pyautogui.scroll(speed)  # scroll up
                    scroll_mode = True
                elif flex_delta < 20:
                    speed = int((20 - flex_delta) * 0.5) + 10
                    pyautogui.scroll(-speed)  # scroll down
                    scroll_mode = True

                # --- LEFT CLICK GATEWAY (Protected by clicks_allowed) ---
                if left_distance < 30 and clicks_allowed:
                    if not left_clicked:
                        pyautogui.click()
                        left_clicked = True
                        print("discrete left click registered!")
                else:
                    if left_distance >= 30 or not clicks_allowed:
                        left_clicked = False

                # --- RIGHT CLICK GATEWAY (Protected by clicks_allowed) ---
                if right_distance < 30 and clicks_allowed:
                    if not right_clicked:
                        pyautogui.click(button="right")
                        right_clicked = True
                        print("discrete right click registered!")
                else:
                    if right_distance >= 30 or not clicks_allowed:
                        right_clicked = False

                # --- MOUSE ENGINE ---
                # Mouse navigation runs freely unless you are scrolling
                if not scroll_mode:
                    screen_x = int(((ix / frame_width) * screen_width) * sensitivity)
                    screen_y = int(((iy / frame_height) * screen_height) * sensitivity)

                    # SAFETY BOUND clamping
                    screen_x = max(0, min(screen_x, screen_width - 1))
                    screen_y = max(0, min(screen_y, screen_height - 1))

                    # Apply Smoothing Filter
                    cloc_x = ploc_x + (screen_x - ploc_x) / smoothing
                    cloc_y = ploc_y + (screen_y - ploc_y) / smoothing

                    # Drive OS Mouse event
                    pyautogui.moveTo(cloc_x, cloc_y)

                    # Save coordinates for the next loop run
                    ploc_x, ploc_y = cloc_x, cloc_y

                # Render overlay graphics onto the frame
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Visual HUD color to indicate if click safety is ready
                hud_color = (0, 255, 0) if clicks_allowed else (0, 0, 255)
                cv2.putText(
                    frame,
                    f"Normal Z: {palm_unit_normal_z:.4f}, Clicked allowed : {clicks_allowed}",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    hud_color,
                    2,
                )

                cv2.circle(frame, (ix, iy), 5, (0, 255, 0), cv2.FILLED)  # Index
                cv2.circle(frame, (tx, ty), 5, (255, 0, 0), cv2.FILLED)  # Thumb
                cv2.circle(frame, (mx, my), 5, (0, 0, 255), cv2.FILLED)  # Middle
                cv2.circle(frame, (kx, ky), 5, (255, 255, 255), cv2.FILLED)  # Knuckle

    cv2.imshow("original window", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()