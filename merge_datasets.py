import os
import shutil
import random

# ---- CONFIG ----
datasets = [
    {"name": "fahimah", "path": "Fahimah_PPE_Dataset"},
    {"name": "arathi", "path": "raw_exports/Arathi_PPE_Final"},
    {"name": "fawaz", "path": "raw_exports/Fawaz_PPE_Dataset"},
]

output_base = "merged_ppe_dataset"
split_ratio = 0.8  # 80% train, 20% val
random.seed(42)  # reproducible shuffle

# ---- SETUP OUTPUT FOLDERS ----
for split in ["train", "val"]:
    os.makedirs(f"{output_base}/images/{split}", exist_ok=True)
    os.makedirs(f"{output_base}/labels/{split}", exist_ok=True)

all_pairs = []  # (new_image_name, source_image_path, new_label_name, source_label_path)

# ---- COLLECT AND PREFIX FILES FROM EACH DATASET ----
for dataset in datasets:
    name = dataset["name"]
    images_folder = os.path.join(dataset["path"], "images")
    labels_folder = os.path.join(dataset["path"], "labels")

    if not os.path.exists(images_folder):
        print(f"WARNING: {images_folder} not found, skipping {name}")
        continue

    image_files = sorted([f for f in os.listdir(images_folder) if f.endswith(".jpg")])
    print(f"{name}: found {len(image_files)} images")

    for img_filename in image_files:
        base_name = os.path.splitext(img_filename)[0]  # e.g. frame_000600
        label_filename = base_name + ".txt"

        # Prefix with person's name to avoid filename collisions
        new_img_name = f"{name}_{img_filename}"
        new_label_name = f"{name}_{label_filename}"

        src_img = os.path.join(images_folder, img_filename)
        src_label = os.path.join(labels_folder, label_filename)

        all_pairs.append((new_img_name, src_img, new_label_name, src_label))

print(f"\nTotal combined images: {len(all_pairs)}")

# ---- SHUFFLE AND SPLIT ----
random.shuffle(all_pairs)
split_point = int(len(all_pairs) * split_ratio)

train_pairs = all_pairs[:split_point]
val_pairs = all_pairs[split_point:]

print(f"Train: {len(train_pairs)} images")
print(f"Val: {len(val_pairs)} images")

# ---- COPY FILES ----
def copy_pairs(pairs, split_name):
    missing_labels = 0
    for i, (new_img_name, src_img, new_label_name, src_label) in enumerate(pairs):
        dst_img = os.path.join(output_base, "images", split_name, new_img_name)
        dst_label = os.path.join(output_base, "labels", split_name, new_label_name)

        if os.path.exists(src_img):
            shutil.copy2(src_img, dst_img)
        else:
            print(f"Missing image: {src_img}")
            continue

        if os.path.exists(src_label):
            shutil.copy2(src_label, dst_label)
        else:
            # Create empty label file if missing (no objects in frame)
            open(dst_label, 'w').close()
            missing_labels += 1

        if i % 500 == 0:
            print(f"  {split_name}: processed {i}/{len(pairs)}")

    return missing_labels

print("\nCopying train files...")
missing_train = copy_pairs(train_pairs, "train")

print("\nCopying val files...")
missing_val = copy_pairs(val_pairs, "val")

print(f"\nDone!")
print(f"Train: {len(train_pairs)} images+labels ({missing_train} empty labels created)")
print(f"Val: {len(val_pairs)} images+labels ({missing_val} empty labels created)")
print(f"\nMerged dataset ready at: {output_base}/")