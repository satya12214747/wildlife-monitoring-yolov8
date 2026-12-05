# check_model.py - Complete model checker
from ultralytics import YOLO
import cv2

print("=" * 60)
print("🔍 MODEL VALIDATION & TESTING SYSTEM")
print("=" * 60)

# Load model
model = YOLO("weights/best.pt")

# ============================================
# 1. LIST ALL TRAINED CLASSES
# ============================================
print("\n📋 YOUR MODEL WAS TRAINED ON THESE CLASSES:")
print("-" * 40)

trained_classes = list(model.names.values())
for i, class_name in enumerate(trained_classes, 1):
    print(f"   {i:2d}. {class_name}")

print(f"\n✅ TOTAL: {len(trained_classes)} classes trained")
print("-" * 40)

# Critical classes check
critical = ["fire", "tiger", "bear", "deer", "fox", "rabbit", "raccoon"]
print("\n⚠️ CRITICAL CLASSES CHECK:")
for c in critical:
    if c in trained_classes:
        print(f"   ✅ {c} - TRAINED")
    else:
        print(f"   ❌ {c} - NOT TRAINED (won't be detected)")

# ============================================
# 2. SINGLE IMAGE TEST (if you have test image)
# ============================================
import os
test_image = "assets/test_image.png"
if os.path.exists(test_image):
    print(f"\n📸 Testing on image: {test_image}")
    results = model(test_image, conf=0.5)
    
    print("\n🔍 DETECTION RESULTS:")
    print("-" * 40)
    
    if len(results[0].boxes) == 0:
        print("   No objects detected")
    else:
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]
            confidence = float(box.conf[0])
            
            # Check if it's a valid trained class
            if class_name in trained_classes:
                print(f"   ✅ {class_name} - {confidence:.2f}% (TRAINED CLASS)")
            else:
                print(f"   ❌ {class_name} - {confidence:.2f}% (⚠️ NOT TRAINED - IGNORE)")
    
    # Show image
    img = results[0].plot()
    cv2.imshow("Detection Test", img)
    cv2.waitKey(1)
    print("\n📷 Image window opened - close it to continue")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ============================================
# 3. WEBCAM TEST WITH VALIDATION
# ============================================
print("\n" + "=" * 60)
print("🎥 LIVE WEBCAM TEST (Press 'q' to quit)")
print("=" * 60)
print(f"✅ Will ONLY show {len(trained_classes)} trained classes")
print("❌ Unknown objects will show 'INVALID/UNKNOWN'")
print("\nStarting in 3 seconds...")
import time
time.sleep(3)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect with lower confidence for testing
    results = model(frame, conf=0.4)
    
    # Create display frame
    display_frame = frame.copy()
    
    # Process each detection
    valid_detections = 0
    invalid_detections = 0
    
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id]
        confidence = float(box.conf[0])
        
        # Get box coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        
        # CHECK IF CLASS IS VALID (TRAINED)
        if class_name in trained_classes:
            # VALID DETECTION - Show in GREEN
            valid_detections += 1
            color = (0, 255, 0)  # Green
            label = f"{class_name} ({confidence:.2f})"
            status = "VALID"
        else:
            # INVALID DETECTION - Show in RED
            invalid_detections += 1
            color = (0, 0, 255)  # Red
            label = f"INVALID/UNKNOWN: {class_name}"
            status = "⚠️ INVALID"
        
        # Draw bounding box
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(display_frame, (x1, y1 - label_h - 5), (x1 + label_w, y1), color, -1)
        
        # Draw label text
        cv2.putText(display_frame, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Print to console
        print(f"{status}: {class_name} (confidence: {confidence:.2f})")
    
    # Show summary on screen
    summary = f"VALID: {valid_detections} | INVALID: {invalid_detections}"
    cv2.putText(display_frame, summary, (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Show trained classes list on screen
    y_pos = 70
    cv2.putText(display_frame, "TRAINED CLASSES:", (10, y_pos),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    y_pos += 20
    for i, cls in enumerate(trained_classes[:8]):  # Show first 8
        cv2.putText(display_frame, f"  {i+1}. {cls}", (10, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        y_pos += 15
    
    cv2.imshow("Model Validation - VALID(Green) vs INVALID(Red)", display_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 60)
print("✅ TEST COMPLETE")
print("=" * 60)
print(f"\n📊 SUMMARY:")
print(f"   Trained classes: {len(trained_classes)}")
print(f"   Valid detections will show in GREEN")
print(f"   Invalid/Unknown detections will show in RED")