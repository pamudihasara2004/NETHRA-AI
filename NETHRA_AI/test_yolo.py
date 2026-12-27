from ultralytics import YOLO
from pathlib import Path
import cv2

# Load pretrained YOLOv8 nano model
print("Loading YOLO model...")

model = YOLO("yolov8n.pt")

print("Model loaded successfully!")

# Get image path
image_path = input("Enter image path: ").strip().strip('"')

# Check image
if not Path(image_path).exists():
    print("Image not found!")
    exit()

# Perform object detection
print("Detecting objects...")

results = model.predict(
    source=image_path,
    conf=0.4,
    save=False
)

# Create output folder
output_folder = Path("outputs")
output_folder.mkdir(exist_ok=True)

# Get detection results
result = results[0]

# Count detected objects
total_objects = len(result.boxes)

print("\nDetection Results")
print("----------------------")

print("Total Objects:", total_objects)

# Count objects by class
counts = {}

for box in result.boxes:
    class_id = int(box.cls[0])
    class_name = model.names[class_id]
    confidence = float(box.conf[0])

    counts[class_name] = counts.get(class_name, 0) + 1

    print(f"{class_name} - Confidence: {confidence:.2f}")

print("\nObject Counts:")

for name, count in counts.items():
    print(f"{name}: {count}")

# Draw bounding boxes
annotated_image = result.plot()

# Save result
output_path = output_folder / "yolo_test_result.jpg"

cv2.imwrite(str(output_path), annotated_image)

print("\nResult saved at:", output_path)