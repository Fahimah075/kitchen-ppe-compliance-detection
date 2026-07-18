import cv2
import os

# Config
images_folder = "kitchen_ppe_dataset/images/train"
labels_folder = "kitchen_ppe_dataset/labels/train"
output_folder = "verification_check"
class_names = ["Hairnet", "No_Hairnet", "Mask", "No_Mask", "Uniform", 
               "No_Uniform", "Headset", "Gloves", "No_Gloves", "Shoes", "No_Shoes"]

os.makedirs(output_folder, exist_ok=True)

# Pick a few sample frames to check (spread across the video)
sample_frames = ["frame_000000.jpg", "frame_001000.jpg", "frame_002000.jpg", 
                  "frame_003000.jpg", "frame_003400.jpg"]

for img_name in sample_frames:
    img_path = os.path.join(images_folder, img_name)
    label_path = os.path.join(labels_folder, img_name.replace(".jpg", ".txt"))

    if not os.path.exists(img_path):
        print(f"Skipping {img_name} - image not found")
        continue

    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id, x_center, y_center, bw, bh = parts
            class_id = int(class_id)
            x_center, y_center, bw, bh = float(x_center), float(y_center), float(bw), float(bh)

            # Convert normalized YOLO coords to pixel coords
            x1 = int((x_center - bw / 2) * w)
            y1 = int((y_center - bh / 2) * h)
            x2 = int((x_center + bw / 2) * w)
            y2 = int((y_center + bh / 2) * h)

            label_text = class_names[class_id] if class_id < len(class_names) else f"ID_{class_id}"
            color = (0, 255, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    out_path = os.path.join(output_folder, img_name)
    cv2.imwrite(out_path, img)
    print(f"Saved: {out_path}")

print("\nDone! Check the 'verification_check' folder to visually confirm your labels.")