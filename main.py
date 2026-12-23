import math
import time
import cv2
import mediapipe as mp
import pyautogui
from hud import draw_hud, draw_music_guide 
import subprocess


# ---------- SETTINGS ----------
margin = 0.2           
smoothing = 0.4        
click_limit = 0.3
release_limit = 0.45
freeze_limit = 0.55
scroll_speed = 1
volume_step = 5                                      
volume_cooldown = 0.2  
skip_cooldown = 1.5   
# ---------- FUNCTIONS ----------

tips = [8, 12, 16, 20]
joints = [6, 10, 14, 18]

def stretch(value):
    value = (value - margin) / (1 - 2 * margin)
    value = max(value, 0.005)
    value = min(value, 0.995)
    return value

def count_fingers(hand):
    wrist = (hand[0].x, hand[0].y)
    count = 0
    for tip, joint in zip(tips, joints):
        tip_distance = math.dist(wrist, (hand[tip].x, hand[tip].y))
        joint_distance = math.dist(wrist, (hand[joint].x, hand[joint].y))
        if tip_distance > joint_distance:
            count = count + 1
    return count


def change_volume(amount):                           
    script = f"set volume output volume ((output volume of (get volume settings)) + ({amount}))"
    subprocess.Popen(["osascript", "-e", script])


def spotify(command):                                
    script = f'if application "Spotify" is running then tell application "Spotify" to {command}'
    subprocess.Popen(["osascript", "-e", script])

# ---------- SETUP ----------
vision = mp.tasks.vision
options = vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

# webcam setup
webcam = cv2.VideoCapture(0)

# mouse setup
pyautogui.PAUSE = 0
screen_width, screen_height = pyautogui.size()
smooth_x, smooth_y = pyautogui.position()
pinching = False
fist = False
last_volume_time = 0  
last_skip_time = 0    

# ---------- LOOP ----------
while True:
    result = webcam.read()
    okay = result[0]
    frame = result[1]

    if okay:
        frame = cv2.flip(frame, 1)

        # convert photo for mediapipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # find the hand
        timestamp = int(time.monotonic() * 1000)
        hands = detector.detect_for_video(image, timestamp)

        # photo size in pixels
        height = frame.shape[0]
        width = frame.shape[1]

        for hand in hands.hand_landmarks:
            # index fingertip: aims the cursor
            tip = hand[8]

            mouse_x = stretch(tip.x) * screen_width
            mouse_y = stretch(tip.y) * screen_height

            # thumb and middle fingertips: do the click
            thumb = hand[4]
            thumb_x = int(thumb.x * width)
            thumb_y = int(thumb.y * height)

            middle = hand[12]
            middle_x = int(middle.x * width)
            middle_y = int(middle.y * height)

            # how big the hand looks
            wrist = (hand[0].x * width, hand[0].y * height)
            middle_base = (hand[9].x * width, hand[9].y * height)
            hand_size = math.dist(wrist, middle_base)

            # how close the fingertips are
            distance = math.dist((middle_x, middle_y), (thumb_x, thumb_y))
            pinch = distance / hand_size

            # ----- count fingers -----
            fingers = count_fingers(hand)

            # ----- POWER 1: move the cursor -----
            if pinch > freeze_limit and fingers != 2 and fingers != 3:   
                smooth_x = smooth_x + (mouse_x - smooth_x) * smoothing
                smooth_y = smooth_y + (mouse_y - smooth_y) * smoothing
                pyautogui.moveTo(smooth_x, smooth_y)

            # ----- POWER 2: fist = play/pause -----
            if fingers == 0 and not fist:
                pyautogui.press("space")
                print("pause!")
                fist = True
            elif fingers >= 2:
                fist = False

            # ----- POWER 3: two fingers = scroll -----
            if fingers == 2:                         
                if tip.y < 0.4:
                    pyautogui.scroll(scroll_speed)
                elif tip.y > 0.6:
                    pyautogui.scroll(-scroll_speed)


             # ----- POWER 4: three fingers = music -----  
            now = time.monotonic()
            if fingers == 3 and pinch > freeze_limit:
                if tip.x > 0.8 or tip.x < 0.2:
                    # far left or right: change song
                    if now - last_skip_time > skip_cooldown:
                        if tip.x > 0.8:
                            spotify("next track")
                            print("next!")
                        else:
                            spotify("previous track")
                            print("previous!")
                        last_skip_time = now
                else:
                    # in the middle: change volume
                    if now - last_volume_time > volume_cooldown:
                        if tip.y < 0.4:
                            change_volume(volume_step)
                            last_volume_time = now
                        elif tip.y > 0.6:
                            change_volume(-volume_step)
                            last_volume_time = now

            # ----- POWER 5: pinch = click -----
            if pinch < click_limit and not pinching and fingers > 0 and fingers != 2:   # 🟢 NEW: no clicks while scrolling
                pyautogui.click()
                print("click!")
                pinching = True
            elif pinch > release_limit: 
                pinching = False

            # ----- draw the Iron Man look -----   🟢 NEW: this whole block
            if pinching:
                mode = "CLICK"
            elif fingers == 0:
                mode = "PAUSE"
            elif fingers == 2:
                if tip.y < 0.4:
                    mode = "SCROLL UP"
                elif tip.y > 0.6:
                    mode = "SCROLL DOWN"
                else:
                    mode = "SCROLL"
            elif fingers == 3:
                mode = "MUSIC"
            else:
                mode = "AIM"
            frame = draw_hud(frame, hand, mode)

            if fingers == 3 and pinch > freeze_limit:
                frame = draw_music_guide(frame, tip)

        # ----- draw the active area -----
        left = int(margin * width)
        top = int(margin * height)
        cv2.rectangle(frame, (left, top), (width - left, height - top), (255, 255, 0), 2)

        cv2.imshow("me", frame)

    if cv2.waitKey(1) == ord("q"):
        break


# ---------- CLEANUP ----------       
webcam.release()
detector.close()
cv2.destroyAllWindows()