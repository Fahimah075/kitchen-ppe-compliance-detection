import cv2
import os

# Config
images_folder = "kitchen_ppe_dataset/images/train"
labels_folder = "kitchen_ppe_dataset/labels/train"
output_folder = "verification_check_full"
class_names = ["Hairnet", "No_Hairnet", "Mask", "No_Mask", "Uniform", 
               "No_Uniform", "Headset", "Gloves", "No_Gloves", "Shoes", "No_Shoes"]

# Violation classes (No_X) will show in RED, compliant classes in GREEN
violation_classes = ["No_Hairnet", "No_Mask", "No_Uniform", "No_Gloves", "No_Shoes"]

os.makedirs(output_folder, exist_ok=True)

# Check every 100 frames across the 0-1000 range
step = 100
max_frame = 1000

results = []  # (frame_number, box_count, labels_found)

for frame_num in range(0, max_frame + 1, step):
    img_name = f"frame_{frame_num:06d}.jpg"
    label_name = f"frame_{frame_num:06d}.txt"

    img_path = os.path.join(images_folder, img_name)
    label_path = os.path.join(labels_folder, label_name)

    # Some frames might be in val instead of train - check both
    if not os.path.exists(img_path):
        img_path = img_path.replace("/train", "/val")
        label_path = label_path.replace("/train", "/val")

    if not os.path.exists(img_path):
        results.append((frame_num, "MISSING IMAGE", ""))
        continue

    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    box_count = 0
    labels_found = []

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

            x1 = int((x_center - bw / 2) * w)
            y1 = int((y_center - bh / 2) * h)
            x2 = int((x_center + bw / 2) * w)
            y2 = int((y_center + bh / 2) * h)

            label_text = class_names[class_id] if class_id < len(class_names) else f"ID_{class_id}"

            # Choose color based on violation vs compliant
            if label_text in violation_classes:
                color = (0, 0, 255)   # red (BGR order)
            else:
                color = (0, 255, 0)   # green

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            box_count += 1
            labels_found.append(label_text)

    out_path = os.path.join(output_folder, img_name)
    cv2.imwrite(out_path, img)

    results.append((frame_num, box_count, ", ".join(labels_found)))

# Print summary table
print(f"\n{'Frame':<10}{'Box Count':<12}{'Labels Found'}")
print("-" * 70)
for frame_num, count, labels in results:
    flag = " <-- CHECK THIS" if isinstance(count, int) and count <= 1 else ""
    print(f"{frame_num:<10}{str(count):<12}{labels}{flag}")

print(f"\nDone! {len(results)} sample frames saved to '{output_folder}/'")
print("Frames marked 'CHECK THIS' have 0 or 1 boxes - likely missing coverage for some worker.")