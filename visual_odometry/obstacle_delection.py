import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray,(5,5),0)

    edges = cv2.Canny(blur,50,150)

    obstacle_pixels = np.sum(edges)

    if obstacle_pixels > 50000:
        print("Obstacle detected")

    cv2.imshow("Edges", edges)

    if cv2.waitKey(1)==27:
        break

cap.release()