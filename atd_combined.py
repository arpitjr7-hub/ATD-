import os
os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')  # force X11 so Qt renders correctly under Wayland

from ultralytics import YOLO
import cv2
import math
import time
import numpy as np

# ── Models ──────────────────────────────────────────────────────────────────
pose_model = YOLO("yolov8n-pose.pt")   # pose estimation  (hands_movement + suspicious_score + yolo_pose)
det_model  = YOLO("yolov8n.pt")        # object detection (yolo_test)

# ── Camera ───────────────────────────────────────────────────────────────────
def get_camera():
    cap = None
    for index in range(5):
        c = cv2.VideoCapture(index)
        if c.isOpened():
            ret, _ = c.read()
            if ret:
                cap = c
                print(f"Camera found at index {index}")
                break
        c.release()
    if cap is None:
        raise RuntimeError("No working camera found on indices 0-4")

    # Force resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Warm up so auto-exposure settles
    print("Warming up camera sensor...")
    for _ in range(20):
        ret, _ = cap.read()
        if not ret:
            break
    return cap

cap = get_camera()

# ── State ────────────────────────────────────────────────────────────────────
prev_left  = None
prev_right = None

movement_accumulator = 0.0
window_start         = time.time()
suspicious_score     = 0.0
hand_movement_score  = 0.0

# ── Brightness enhancement (software gamma correction) ──────────────────────
GAMMA = 2.0   # > 1 brightens dark frames; tune higher (e.g. 2.5) if still dark
_lut = np.array([min(255, int((i / 255.0) ** (1.0 / GAMMA) * 255))
                 for i in range(256)], dtype=np.uint8)

def brighten(frame):
    return cv2.LUT(frame, _lut)

def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

WIN = "ATD — Anomaly / Threat Detection"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN, 960, 540)

print("ATD Combined — Press 'q' to quit")

fail_count = 0
frame_num  = 0
det_boxes  = []   # cached boxes from the last det_model run
while True:
    ret, frame = cap.read()
    if not ret:
        fail_count += 1
        if fail_count >= 5:
            print("Camera lost – attempting to reconnect...")
            cap.release()
            time.sleep(1)
            cap = get_camera()
            fail_count = 0
        continue
    fail_count = 0
    frame = brighten(frame)   # software gamma boost for dark rooms

    # ── 1. Pose estimation (every frame) ────────────────────────────────────
    pose_results = pose_model(frame, conf=0.5, verbose=False, imgsz=320)
    annotated    = pose_results[0].plot()           # draw skeleton

    if pose_results[0].keypoints is not None:
        kpts = pose_results[0].keypoints.xy
        if len(kpts) > 0:
            person      = kpts[0]
            left_wrist  = person[9]
            right_wrist = person[10]

            if prev_left is not None:
                move_left  = distance(left_wrist,  prev_left)
                move_right = distance(right_wrist, prev_right)
                hand_movement_score  = move_left + move_right
                movement_accumulator += hand_movement_score

            prev_left  = left_wrist
            prev_right = right_wrist

    # ── 2. Suspicious score (reset every second) ──────────────────────────
    if time.time() - window_start >= 1.0:
        suspicious_score     = min(100.0, movement_accumulator / 50.0)
        movement_accumulator = 0.0
        window_start         = time.time()

    # ── 3. Object detection (every 3rd frame to reduce lag) ──────────────────
    frame_num += 1
    if frame_num % 3 == 0:
        det_results = det_model(frame, conf=0.5, verbose=False, imgsz=320)
        det_boxes = []
        for box in det_results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            det_boxes.append((x1, y1, x2, y2,
                              det_results[0].names[int(box.cls[0])],
                              float(box.conf[0])))

    for (x1, y1, x2, y2, label, conf) in det_boxes:
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(annotated, f"{label} {conf:.2f}",
                    (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)

    # ── 4. HUD overlay ────────────────────────────────────────────────────
    h, w = annotated.shape[:2]

    # semi-transparent dark bar at bottom
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, h - 80), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, annotated, 0.45, 0, annotated)

    # Suspicious score colour: green → yellow → red
    score_color = (
        (0, 255, 0)   if suspicious_score < 33 else
        (0, 200, 255) if suspicious_score < 66 else
        (0, 0, 255)
    )

    cv2.putText(annotated,
                f"Hand Movement : {hand_movement_score:.1f}",
                (12, h - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(annotated,
                f"Suspicious Score : {suspicious_score:.1f} / 100",
                (12, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.70, score_color, 2)

    # Suspicious score bar
    bar_x, bar_y, bar_w, bar_h = w - 220, h - 60, 200, 18
    cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    filled = int(bar_w * suspicious_score / 100)
    if filled > 0:
        cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), score_color, -1)
    cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (180, 180, 180), 1)
    cv2.putText(annotated, "Suspicion",
                (bar_x, bar_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    cv2.imshow(WIN, annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
