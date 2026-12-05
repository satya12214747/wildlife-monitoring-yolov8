from ultralytics import YOLO
import cv2

# Custom wildlife model
wild_model = YOLO("weights/best.pt")

# Original YOLO model
human_model = YOLO("weights/yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Wildlife predictions
    wild_results = wild_model(frame)

    # Human predictions
    human_results = human_model(frame)

    # Draw wildlife results
    wild_frame = wild_results[0].plot()

    # Draw human/person detections
    final_frame = human_results[0].plot(img=wild_frame)

    cv2.imshow("Wildlife + Human Detection", final_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()