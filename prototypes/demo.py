from ultralytics import YOLO
import cv2

print("Loading model...")

# Load model
model = YOLO("weights/best.pt")

print("Model loaded successfully!")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not opened")
    exit()

print("Webcam started!")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    # Predict
    results = model(frame)

    # Draw results
    annotated_frame = results[0].plot()

    # Show window
    cv2.imshow("Wildlife Detection", annotated_frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()