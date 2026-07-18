import cv2
from ultralytics import YOLO
import os
from datetime import datetime

# ---- CONFIG ----
model_path = "runs/detect/train3/weights/best.pt"
video_path = "test_videos/test1.mp4"
output_video_path = "outputs/processed_video.mp4"
violations_folder = "outputs/violations"
confidence_threshold = 0.5

class_names = ["Hairnet", "No_Hairnet", "Mask", "No_Mask", "Uniform",
               "No_Uniform", "Headset", "Gloves", "No_Gloves", "Shoes", "No_Shoes"]

violation_classes = ["No_Hairnet", "No_Mask", "No_Uniform", "No_Gloves", "No_Shoes"]

os.makedirs(violations_folder, exist_ok=True)

# ---- LOAD MODEL ----
print("Loading trained model...")
model = YOLO(model_path)

# ---- OPEN VIDEO ----
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f"ERROR: Could not open video at {video_path}")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video: {width}x{height}, {fps} FPS, {total_frames} frames")

# ---- VIDEO WRITER (for saving output) ----
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

# ---- TRACK VIOLATIONS TO AVOID DUPLICATE SCREENSHOTS ----
last_violation_frame = {}  # class_name -> last frame number it was screenshotted
violation_cooldown = fps * 3  # only screenshot same violation type once every 3 seconds

frame_number = 0
violation_count = 0
violation_summary = {}

print("Processing video...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection on this frame
    results = model(frame, conf=confidence_threshold, verbose=False)[0]

    frame_has_violation = False
    violation_labels_this_frame = []

    for box in results.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        label_text = class_names[class_id] if class_id < len(class_names) else f"ID_{class_id}"
        is_violation = label_text in violation_classes

        # Color: red for violation, green for compliant
        color = (0, 0, 255) if is_violation else (0, 255, 0)

        # Draw box and label with confidence score
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label_display = f"{label_text} {confidence:.2f}"
        cv2.putText(frame, label_display, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if is_violation:
            frame_has_violation = True
            violation_labels_this_frame.append(label_text)
            violation_summary[label_text] = violation_summary.get(label_text, 0) + 1

    # Add overlay text showing violation count
    cv2.putText(frame, f"Frame: {frame_number}  Violations detected: {violation_count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Save screenshot if violation found and cooldown has passed for that class
    if frame_has_violation:
        for v_label in set(violation_labels_this_frame):
            last_frame = last_violation_frame.get(v_label, -violation_cooldown)
            if frame_number - last_frame >= violation_cooldown:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                screenshot_name = f"violation_{v_label}_frame{frame_number:06d}_{timestamp}.jpg"
                screenshot_path = os.path.join(violations_folder, screenshot_name)
                cv2.imwrite(screenshot_path, frame)
                last_violation_frame[v_label] = frame_number
                violation_count += 1
                print(f"  Violation saved: {screenshot_name}")

    # Write frame to output video
    out.write(frame)

    if frame_number % 100 == 0:
        print(f"Processed frame {frame_number}/{total_frames}")

    frame_number += 1

cap.release()
out.release()

print(f"\nDone! Processed {frame_number} frames.")
print(f"Processed video saved to: {output_video_path}")
print(f"Total violation screenshots saved: {violation_count}")
print(f"\nViolation breakdown:")
for v_class, count in violation_summary.items():
    print(f"  {v_class}: {count} detections")