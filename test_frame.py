from ultralytics import YOLO
import cv2

cap = cv2.VideoCapture(0)
ret, frame = cap.read()
if ret:
    cv2.imwrite("test_frame.jpg", frame)
    pose_model = YOLO("yolov8n-pose.pt")
    res = pose_model(frame, conf=0.5, verbose=False)
    cv2.imwrite("test_annotated.jpg", res[0].plot())
