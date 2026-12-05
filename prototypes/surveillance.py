# surveillance.py - FINAL VERSION with validation
from ultralytics import YOLO
import cv2
from playsound import playsound
import threading

# Load model
wild_model = YOLO("weights/best.pt")

# Get trained classes list
TRAINED_CLASSES = list(wild_model.names.values())
print("=" * 50)
print("🔍 WILDLIFE SURVEILLANCE SYSTEM")
print("=" * 50)
print(f"✅ TRAINED TO DETECT: {', '.join(TRAINED_CLASSES)}")
print("=" * 50)

# Open webcam
cap = cv2.VideoCapture(0)

# Alert system
alert_playing = False

def play_alert():
    global alert_playing
    alert_playing = True
    playsound("assets/alert.mp3")
    alert_playing = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect
    results = wild_model(frame, conf=0.6)
    final_frame = results[0].plot()

    # Get detected classes
    detected_classes = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        class_name = wild_model.names[cls_id]
        
        # ONLY add if it's a trained class
        if class_name in TRAINED_CLASSES:
            detected_classes.append(class_name)
        else:
            print(f"⚠️ IGNORING: {class_name} (not in training data)")

    # ALERTS (only for trained classes that exist)
    if "fire" in detected_classes:
        print("🔥 FIRE ALERT!")
        cv2.putText(final_frame, "FIRE ALERT!", (50, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        if not alert_playing:
            threading.Thread(target=play_alert).start()

    if "tiger" in detected_classes:
        print("⚠️ TIGER DETECTED!")
        cv2.putText(final_frame, "DANGEROUS ANIMAL!", (50, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)

    # Show count of valid detections
    cv2.putText(final_frame, f"Detected: {len(detected_classes)}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Wildlife Surveillance", final_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()