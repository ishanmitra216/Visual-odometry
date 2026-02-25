import cv2
import numpy as np

# Camera intrinsic parameters (Jetson IMX219 approx)
fx = 700
fy = 700
cx = 320
cy = 240

K = np.array([[fx, 0, cx],
              [0, fy, cy],
              [0, 0, 1]])

# ORB detector
orb = cv2.ORB_create(3000)

# Matcher
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# Camera capture
cap = cv2.VideoCapture(0)

ret, prev_frame = cap.read()
prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

prev_kp, prev_des = orb.detectAndCompute(prev_gray, None)

# Pose
pose = np.eye(4)

trajectory = np.zeros((600,600,3), dtype=np.uint8)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    kp, des = orb.detectAndCompute(gray, None)

    matches = bf.match(prev_des, des)

    matches = sorted(matches, key=lambda x: x.distance)

    pts1 = np.float32([prev_kp[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp[m.trainIdx].pt for m in matches])

    # Essential matrix
    E, mask = cv2.findEssentialMat(pts1, pts2, K)

    # Recover pose
    _, R, t, mask = cv2.recoverPose(E, pts1, pts2, K)

    # Update pose
    transform = np.eye(4)
    transform[:3,:3] = R
    transform[:3,3] = t.flatten()

    pose = pose @ transform

    x = int(pose[0,3]) + 300
    z = int(pose[2,3]) + 300

    cv2.circle(trajectory, (x,z), 1, (0,255,0), 2)

    cv2.imshow("Camera", frame)
    cv2.imshow("Trajectory", trajectory)

    key = cv2.waitKey(1)

    if key == 27:
        break

    prev_gray = gray
    prev_kp = kp
    prev_des = des

cap.release()
cv2.destroyAllWindows()