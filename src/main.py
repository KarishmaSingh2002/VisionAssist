# src/main.py
import cv2
import time
import numpy as np
from src.detector import Detector
from src.speaker import Speaker
from src.config_local import *  # we'll create this tiny config below

def draw_box(frame, det):
    x1, y1, x2, y2 = det["bbox"]
    label = f"{det['label']} {det['conf']:.2f}"
    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(frame, label, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

def main():
    detector = Detector(model_path=MODEL_PATH, conf_thresh=CONF_THRESH)
    speaker = Speaker(rate=SPEECH_RATE)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    speak_enabled = True
    last_frame_time = time.time()
    print("Press 'q' to quit, 's' to toggle speech feedback.")
    last_action_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame not received")
            break
        h_frame, w_frame = frame.shape[:2]
        detections = detector.predict(frame)

        # sort by area desc so closest/largest items get priority
        detections = sorted(detections, key=lambda d: d["area"], reverse=True)

        # show top-k boxes and speak each unique label with debounce
        seen_labels = set()
        for i, d in enumerate(detections[:TOP_K]):
            draw_box(frame, d)
            # Obstacle heuristic: if height ratio > threshold -> obstacle
            height_ratio = d["h"] / float(h_frame)
            is_obstacle = height_ratio > OBSTACLE_HEIGHT_RATIO
            label_key = d["label"]
            if speak_enabled and (label_key not in seen_labels):
                if is_obstacle:
                    text = f"Obstacle ahead: {d['label']}"
                    speaker.speak(text, key=f"ob_{label_key}")
                else:
                    # approximate distance hint: larger bbox -> closer
                    if d["area"] > CLOSE_AREA_THRESHOLD:
                        text = f"Close {d['label']}"
                    else:
                        text = f"{d['label']}"
                    speaker.speak(text, key=label_key)
                seen_labels.add(label_key)

        # draw center marker
        cv2.circle(frame, (w_frame//2, h_frame//2), 5, (255,0,0), -1)

        cv2.imshow("VisionAssist — press q to quit", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            speak_enabled = not speak_enabled
            print("Speech enabled:", speak_enabled)

        # small throttle: ensure we don't overload TTS calls
        time.sleep(0.01)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
