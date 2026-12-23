import cv2 

#connect to the webcam
webcam = cv2.VideoCapture(0)

#take a photo, mirror it, show it
while True:
    result = webcam.read()
    okay = result[0]
    frame = result[1]

    if okay:
        frame = cv2.flip(frame, 1)
        cv2.imshow ("me", frame)

    if cv2.waitKey(1) == ord("q"):
        break


webcam.release()        #turn webcam off
cv2.destroyAllWindows() #close the window


