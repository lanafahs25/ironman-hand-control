import mediapipe as mp

vision = mp.tasks.vision

#settings for the hand finder
options = vision.HandLandmarkerOptions(
    base_options = mp.tasks.BaseOptions(model_asset_path = "hand_landmarker.task"),
    running_mode = vision.RunningMode.VIDEO, 
    num_hands = 1,
)

#builds hand finder using these settings
detector = vision.HandLandmarker.create_from_options(options)
print("Hand detector ready")

#shuts down
detector.close()