import cv2

def probe_cameras(limit=5):
    for i in range(limit):
        cap = cv2.VideoCapture(i)
        if not cap.isOpened():
            print(f"Index {i}: Could not open.")
            continue
        
        ret, frame = cap.read()
        if not ret:
            print(f"Index {i}: Opened, but could not read frame.")
            cap.release()
            continue
            
        # Check if frame is all black
        is_black = (frame.max() == 0)
        print(f"Index {i}: SUCCESS! Shape: {frame.shape}, Is all black: {is_black}")
        
        cap.release()

if __name__ == "__main__":
    probe_cameras(10)
