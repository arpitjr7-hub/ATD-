from ultralytics import YOLO
import cv2
import math

model = YOLO("yolov8n-pose.pt")
cap = cv2.VideoCapture(0)

prev_left = None
prev_right = None

def distance(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5)

    if results[0].keypoints is not None:
        kpts = results[0].keypoints.xy

        if len(kpts) > 0:
            person = kpts[0]

            left_wrist = person[9]
            right_wrist = person[10]

            if prev_left is not None:
                move_left = distance(left_wrist, prev_left)
                move_right = distance(right_wrist, prev_right)

                movement_score = move_left + move_right
                print(f"Hand movement score: {movement_score:.2f}")

            prev_left = left_wrist
            prev_right = right_wrist

    annotated = results[0].plot()
    cv2.imshow("Hand Movement Tracker", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
