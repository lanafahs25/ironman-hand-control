import time
import cv2
import mediapipe as mp
import pyautogui



margin = 0.2

def stretch (value):
    value = (value - margin)/ (1-2*margin)
    value = max(value, 0.005)
    value = min(value, 0.995)
    return value


#hand detector setup
vision = mp.tasks.vision 
options = vision.HandLandmarkerOptions(
    base_options = mp.tasks.BaseOptions(model_asset_path = "hand_landmarker.task"),
    running_mode = vision.RunningMode.VIDEO,
    num_hands = 1
)

detector = vision.HandLandmarker.create_from_options (options)


#webcam setup
webcam = cv2.VideoCapture(0)

pyautogui.PAUSE = 0
screen_width, screen_height = pyautogui.size()

smoothing = 0.4

smooth_x, smooth_y = pyautogui.position()
 


while True:
    result = webcam.read()
    okay = result[0]
    frame = result[1]

    if okay:
        frame = cv2.flip(frame, 1)

        #convert photo for mediapipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        #find the hand
        timestamp = int(time.monotonic() * 1000)
        hands = detector.detect_for_video(image, timestamp)

        # photo size in pixels
        height = frame.shape[0]
        width = frame.shape[1]

        # draw a dot on every point
        for hand in hands.hand_landmarks:
            for point in hand:
                x = int(point.x * width)
                y = int(point.y * height)
                cv2.circle(frame, (x, y), 6, (0, 255, 0), -1)

            tip = hand[8]
            tip_x = int(tip.x * width)
            tip_y = int(tip.y * height)
            cv2.circle(frame, (tip_x, tip_y), 14, (0, 0, 255), -1)


            mouse_x = stretch(tip.x) * screen_width
            mouse_y = stretch(tip.y) * screen_height

            smooth_x = smooth_x + (mouse_x - smooth_x) * smoothing
            smooth_y = smooth_y + (mouse_y - smooth_y) *smoothing
            pyautogui.moveTo(smooth_x, smooth_y)

        left = int(margin * width)
        top = int(margin * height)
        cv2.rectangle(frame, (left, top), (width - left, height - top), (255, 255, 0), 2)
        cv2.imshow("me", frame)

    if cv2.waitKey(1) == ord("q"):
        break


webcam.release()
detector.close()
cv2.destroyAllWindows()



    