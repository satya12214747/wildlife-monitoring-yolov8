# detect_multiple.py - Test detection on multiple objects in one frame
from ultralytics import YOLO
import cv2
import os

# Load model
model = YOLO("weights/best.pt")

# OPTION 1: Test on an image file (if you have one)
image_path = "assets/test_image.png"  # Change to your image path

if os.path.exists(image_path):
    print(f"📸 Testing on: {image_path}")
    results = model(image_path, conf=0.5)
    
    # Get ALL detections
    boxes = results[0].boxes
    print(f"\n✅ Found {len(boxes)} objects in this image:")
    
    for i, box in enumerate(boxes, 1):
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id]
        confidence = float(box.conf[0])
        print(f"   {i}. {class_name} (confidence: {confidence:.2f})")
    
    # Show image with all detections
    img_with_boxes = results[0].plot()
    cv2.imshow("All Detections", img_with_boxes)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# OPTION 2: Test with webcam (real-time multiple detection)
print("\n" + "="*50)
print("REAL-TIME MULTIPLE OBJECT DETECTION")
print("="*50)
print("This will detect ALL objects in camera view")
print("Press 'q' to quit\n")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect ALL objects (confidence threshold 0.5)
    results = model(frame, conf=0.5)
    
    # Get frame with ALL bounding boxes
    annotated_frame = results[0].plot()
    
    # Count and display ALL detections
    num_detections = len(results[0].boxes)
    
    # Show count on screen
    cv2.putText(annotated_frame, f"Objects Detected: {num_detections}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                1, (0, 255, 0), 2)
    
    # List all detected objects (top of screen)
    if num_detections > 0:
        detected_classes = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]
            if class_name not in detected_classes:
                detected_classes.append(class_name)
        
        classes_text = ", ".join(detected_classes)
        cv2.putText(annotated_frame, f"Found: {classes_text}", 
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, (255, 255, 0), 2)
    
    cv2.imshow("Multiple Object Detection", annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()