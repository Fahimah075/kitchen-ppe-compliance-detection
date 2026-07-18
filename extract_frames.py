import cv2
import os

# Paths
video_path = "raw_exports/fahimah_video1/PPE_1.mp4"
output_folder = "extracted_frames"

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Open the video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Could not open video file. Check the path.")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Total frames in video: {total_frames}")

frame_number = 0
saved_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break  # No more frames

    # Format filename to match CVAT's naming: frame_000000.png
    filename = f"frame_{frame_number:06d}.jpg"
    filepath = os.path.join(output_folder, filename)

    cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    saved_count += 1

    if frame_number % 500 == 0:
        print(f"Processed frame {frame_number}/{total_frames}")

    frame_number += 1

cap.release()
print(f"\nDone! Extracted {saved_count} frames into '{output_folder}/'")