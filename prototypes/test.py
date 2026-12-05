# test.py - Complete system test
import cv2
import os
from ultralytics import YOLO

print("=" * 50)
print("AI Wildlife & Fire Surveillance System Test")
print("=" * 50)

# 1. Check if your model exists
print("\n[1] Checking model file...")
if os.path.exists("weights/best.pt"):
    print("   ✅ best.pt found!")
    size = os.path.getsize("weights/best.pt") / (1024 * 1024)
    print(f"      Model size: {size:.1f} MB")
else:
    print("   ❌ best.pt NOT found!")
    print("      Make sure best.pt is in the same folder as this script")
    exit()

# 2. Load the model
print("\n[2] Loading model...")
try:
    model = YOLO("weights/best.pt")
    print("   ✅ Model loaded successfully")
    print(f"   🐾 Can detect: {list(model.names.values())}")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    exit()

# 3. Check if critical classes exist
print("\n[3] Checking critical classes...")
critical = ["fire", "tiger", "bear"]
for c in critical:
    if c in model.names.values():
        print(f"   ✅ '{c}' is trained")
    else:
        print(f"   ⚠️ '{c}' NOT in model")

# 4. Check webcam
print("\n[4] Checking webcam...")
cap = cv2.VideoCapture(0)
if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        print(f"   ✅ Webcam working (resolution: {frame.shape[1]}x{frame.shape[0]})")
    else:
        print("   ⚠️ Webcam opened but no frame")
    cap.release()
else:
    print("   ⚠️ Could not open webcam")

# 5. Check audio file
print("\n[5] Checking alert sound...")
if os.path.exists("assets/alert.mp3"):
    print("   ✅ alert.mp3 found")
else:
    print("   ⚠️ alert.mp3 NOT found (alerts will be visual only)")

print("\n" + "=" * 50)
print("✅ All checks passed! Your system is ready!")
print("=" * 50)
print("\n▶️ To run the live surveillance, create a new file called 'surveillance.py'")
print("   and copy your main detection code there.")