# surveillance_all.py - Detects ALL objects in frame
from ultralytics import YOLO
import cv2
import threading
from collections import Counter

# Load model
model = YOLO("weights/best.pt")

# Alert system
alert_playing = False
DANGEROUS_ANIMALS = ["tiger", "bear"]  # only classes the model was trained on

def play_alert():
    global alert_playing
    alert_playing = True
    try:
        from playsound import playsound
        playsound("assets/alert.mp3")
    except:
        print("🔊 ALERT!")
    alert_playing = False

# Start webcam
cap = cv2.VideoCapture(0)
print("🎥 MULTI-OBJECT SURVEILLANCE STARTED")
print("="*50)
print("Detecting ALL objects in frame...")
print("Press 'q' to quit\n")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # Detect ALL objects (lower confidence to catch more)
    results = model(frame, conf=0.4, iou=0.5)
    
    # Get ALL detections
    boxes = results[0].boxes
    num_detections = len(boxes)
    
    # Count each type of object
    detected_counts = Counter()
    detected_names = []
    
    for box in boxes:
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id]
        detected_counts[class_name] += 1
        detected_names.append(class_name)
    
    # Annotate frame
    annotated_frame = results[0].plot()
    
    # --- DISPLAY ALL INFO ON SCREEN ---
    
    # 1. Total count
    cv2.putText(annotated_frame, f"Total Objects: {num_detections}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (0, 255, 0), 2)
    
    # 2. List of all objects found
    if detected_names:
        unique_objects = list(set(detected_names))
        objects_text = ", ".join(unique_objects[:5])  # Show first 5
        cv2.putText(annotated_frame, f"Found: {objects_text}", 
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, (255, 255, 0), 2)
    
    # 3. Detailed counts (bottom of screen)
    y_offset = annotated_frame.shape[0] - 30
    for obj, count in detected_counts.items():
        cv2.putText(annotated_frame, f"{obj}: {count}", 
                    (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, (200, 200, 200), 1)
        y_offset -= 20
        if y_offset < 50:
            break
    
    # 4. ALERTS for dangerous animals & fire
    alerts = []
    if "fire" in detected_names:
        alerts.append("🔥 FIRE!")
        if not alert_playing:
            threading.Thread(target=play_alert, daemon=True).start()
    
    for animal in DANGEROUS_ANIMALS:
        if animal in detected_names:
            alerts.append(f"⚠️ {animal.upper()}!")
    
    if alerts:
        alert_text = " | ".join(alerts)
        cv2.putText(annotated_frame, alert_text, 
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.9, (0, 0, 255), 2)
        print(f"[Frame {frame_count}] {alert_text}")
    
    # Print summary every 30 frames
    if frame_count % 30 == 0 and num_detections > 0:
        print(f"\n📊 Frame {frame_count}: Found {num_detections} objects")
        for obj, count in detected_counts.items():
            print(f"   - {obj}: {count}")
        print()
    
    # Show frame
    cv2.imshow("Multi-Object Surveillance", annotated_frame)
    
    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\n✅ Surveillance stopped")
print(f"Total frames processed: {frame_count}")