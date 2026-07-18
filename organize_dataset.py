import os
import shutil

# ---- CONFIG ----
images_folder = "extracted_frames"
labels_folder = "raw_exports/fahimah_video1/obj_train_data"
output_base = "kitchen_ppe_dataset"
split_ratio = 0.8  # 80% train, 20% val

# ---- SETUP OUTPUT FOLDERS ----
for split in ["train", "val"]:
    os.makedirs(f"{output_base}/images/{split}", exist_ok=True)
    os.makedirs(f"{output_base}/labels/{split}", exist_ok=True)

# ---- GET SORTED LIST OF FRAMES ----
all_files = sorted([f for f in os.listdir(images_folder) if f.endswith(".jpg")])
# Only use frames 0-1000 (verified good annotation coverage)
image_files = [f for f in all_files if int(f.replace("frame_", "").replace(".jpg", "")) <= 1000]
total = len(image_files)
split_point = int(total * split_ratio)

print(f"Total frames: {total}")
print(f"Train: frames 0 to {split_point - 1} ({split_point} frames)")
print(f"Val: frames {split_point} to {total - 1} ({total - split_point} frames)")

copied_train = 0
copied_val = 0
missing_labels = 0

for i, img_filename in enumerate(image_files):
    base_name = os.path.splitext(img_filename)[0]  # e.g. frame_000000
    label_filename = base_name + ".txt"
    label_src = os.path.join(labels_folder, label_filename)

    # Decide split
    split = "train" if i < split_point else "val"

    # Copy image
    img_src = os.path.join(images_folder, img_filename)
    img_dst = os.path.join(output_base, "images", split, img_filename)
    shutil.copy2(img_src, img_dst)

    # Copy label (if it exists)
    if os.path.exists(label_src):
        label_dst = os.path.join(output_base, "labels", split, label_filename)
        shutil.copy2(label_src, label_dst)
    else:
        # Create an empty label file (means "no objects in this frame")
        label_dst = os.path.join(output_base, "labels", split, label_filename)
        open(label_dst, 'w').close()
        missing_labels += 1

    if split == "train":
        copied_train += 1
    else:
        copied_val += 1

    if i % 500 == 0:
        print(f"Processed {i}/{total}")

print(f"\nDone!")
print(f"Train images+labels: {copied_train}")
print(f"Val images+labels: {copied_val}")
print(f"Frames with no label file (created empty): {missing_labels}")