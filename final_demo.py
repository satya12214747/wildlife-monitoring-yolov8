"""
AI Wildlife & Fire Surveillance System - final demo

Detects:
  * wildlife + fire        -> custom YOLOv8s model (best.pt, 11 classes)
  * people (poachers)      -> pretrained COCO model (yolov8n.pt, class 0 only)

Alerts:
  * FIRE              - only after fire is seen in several consecutive frames (fewer false alarms)
  * DANGEROUS ANIMAL  - tiger / bear
  * INTRUSION         - a person standing inside the protected zone

Usage:
  python final_demo.py                          # webcam 0
  python final_demo.py --source video.mp4       # video file
  python final_demo.py --source assets/test_image.png  # single image (press any key to close)
  python final_demo.py --source assets/test_image.png --no-show   # headless, just save output.jpg
  python final_demo.py --conf 0.7 --fire-conf 0.85
Press 'q' to quit the live view.
"""
import argparse
import os
import threading
import time

import cv2
import numpy as np
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
WILD_MODEL_PATH = os.path.join(HERE, "weights", "best.pt")
PERSON_MODEL_PATH = os.path.join(HERE, "weights", "yolov8n.pt")
ALERT_SOUND = os.path.join(HERE, "assets", "alert.mp3")

DANGEROUS_ANIMALS = {"tiger", "bear"}
FIRE_CONFIRM_FRAMES = 5      # fire must appear in this many frames in a row
ALERT_COOLDOWN_SEC = 5       # minimum gap between two alarm sounds

# Protected zone as fractions of frame width/height, so it fits any resolution
PROTECTED_ZONE = [(0.15, 0.25), (0.85, 0.25), (0.85, 0.95), (0.15, 0.95)]

RED, ORANGE, GREEN, WHITE = (0, 0, 255), (0, 165, 255), (0, 200, 0), (255, 255, 255)


# ---------------------------------------------------------------- alarm sound
_alarm_lock = threading.Lock()
_last_alarm = 0.0


def _play_sound():
    try:
        from playsound import playsound
        playsound(ALERT_SOUND)
    except Exception:
        print("\a[ALERT] (could not play alert.mp3)")
    finally:
        _alarm_lock.release()


def trigger_alarm():
    global _last_alarm
    if time.time() - _last_alarm < ALERT_COOLDOWN_SEC:
        return
    if _alarm_lock.acquire(blocking=False):
        _last_alarm = time.time()
        threading.Thread(target=_play_sound, daemon=True).start()


# ---------------------------------------------------------------- helpers
def zone_polygon(frame):
    h, w = frame.shape[:2]
    return np.array([(int(x * w), int(y * h)) for x, y in PROTECTED_ZONE], np.int32)


def inside_zone(point, polygon):
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def draw_box(img, xyxy, label, color):
    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    y_text = max(y1, th + 6)
    cv2.rectangle(img, (x1, y_text - th - 6), (x1 + tw + 4, y_text), color, -1)
    cv2.putText(img, label, (x1 + 2, y_text - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 2)


def draw_banner(img, text, row, color):
    y = 40 + row * 40
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.rectangle(img, (10, y - th - 10), (20 + tw, y + 8), color, -1)
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2)


# ---------------------------------------------------------------- core
class Surveillance:
    def __init__(self, conf, fire_conf, person_conf):
        self.wild_model = YOLO(WILD_MODEL_PATH)
        self.person_model = YOLO(PERSON_MODEL_PATH)
        self.conf, self.fire_conf, self.person_conf = conf, fire_conf, person_conf
        self.fire_streak = 0
        print("Trained classes:", ", ".join(self.wild_model.names.values()))

    def process(self, frame, single_image=False):
        out = frame.copy()
        polygon = zone_polygon(frame)
        cv2.polylines(out, [polygon], True, RED, 2)
        cv2.putText(out, "PROTECTED ZONE", tuple(polygon[0] + [5, 20]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 1)

        # --- wildlife + fire (run at the lower threshold, filter per class below)
        wild = self.wild_model(frame, conf=min(self.conf, self.fire_conf), verbose=False)[0]
        fire_seen, animals = False, []
        for box in wild.boxes:
            name = self.wild_model.names[int(box.cls[0])]
            score = float(box.conf[0])
            if name == "fire":
                if score < self.fire_conf:
                    continue
                fire_seen = True
                draw_box(out, box.xyxy[0], f"FIRE {score:.2f}", RED)
            else:
                if score < self.conf:
                    continue
                animals.append(name)
                color = ORANGE if name in DANGEROUS_ANIMALS else GREEN
                draw_box(out, box.xyxy[0], f"{name} {score:.2f}", color)

        # --- people (COCO class 0 only)
        people = self.person_model(frame, conf=self.person_conf, classes=[0], verbose=False)[0]
        intruders = 0
        for box in people.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            centre = ((x1 + x2) // 2, (y1 + y2) // 2)  # works even when feet are out of frame
            inside = inside_zone(centre, polygon)
            intruders += inside
            draw_box(out, box.xyxy[0],
                     f"{'INTRUDER' if inside else 'person'} {float(box.conf[0]):.2f}",
                     RED if inside else (255, 120, 0))

        # --- alerts
        self.fire_streak = self.fire_streak + 1 if fire_seen else 0
        fire_confirmed = fire_seen and (single_image or self.fire_streak >= FIRE_CONFIRM_FRAMES)
        danger = sorted(set(animals) & DANGEROUS_ANIMALS)

        row = 0
        if fire_confirmed:
            draw_banner(out, "FIRE ALERT!", row, RED); row += 1
            print("[FIRE] FIRE ALERT!")
            trigger_alarm()
        elif fire_seen:
            draw_banner(out, f"possible fire ({self.fire_streak}/{FIRE_CONFIRM_FRAMES})", row, ORANGE); row += 1
        if danger:
            draw_banner(out, "DANGEROUS ANIMAL: " + ", ".join(danger).upper(), row, ORANGE); row += 1
            print("[DANGER] DANGEROUS ANIMAL:", ", ".join(danger))
            trigger_alarm()
        if intruders:
            draw_banner(out, f"INTRUSION: {intruders} person(s) in zone", row, RED); row += 1
            print(f"[INTRUSION] INTRUSION: {intruders} person(s) in protected zone")
            trigger_alarm()

        status = f"animals: {len(animals)}  people: {len(people.boxes)}"
        cv2.putText(out, status, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
        return out


def main():
    ap = argparse.ArgumentParser(description="AI Wildlife & Fire Surveillance")
    ap.add_argument("--source", default="0", help="webcam index, video file or image file")
    ap.add_argument("--conf", type=float, default=0.80, help="min confidence for animals")
    ap.add_argument("--fire-conf", type=float, default=0.80, help="min confidence for fire")
    ap.add_argument("--person-conf", type=float, default=0.50, help="min confidence for people")
    ap.add_argument("--output", default=os.path.join(HERE, "output.jpg"), help="where to save the annotated image")
    ap.add_argument("--no-show", action="store_true", help="do not open a window (image mode only)")
    args = ap.parse_args()

    system = Surveillance(args.conf, args.fire_conf, args.person_conf)
    window = "AI Wildlife & Fire Surveillance System"

    # single image
    if os.path.isfile(args.source) and args.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        frame = cv2.imread(args.source)
        if frame is None:
            raise SystemExit(f"Could not read image: {args.source}")
        out = system.process(frame, single_image=True)
        cv2.imwrite(args.output, out)
        print(f"Saved annotated result to {args.output}")
        if not args.no_show:
            cv2.imshow(window, out)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    # webcam / video
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow(window, system.process(frame))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
