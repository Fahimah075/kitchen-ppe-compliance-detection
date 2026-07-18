# Kitchen Worker PPE Compliance Detection System

A YOLOv8-based computer vision system that detects Personal Protective 
Equipment (PPE) compliance for kitchen workers from CCTV video footage.

## Project Objective

Detect whether kitchen workers are wearing required PPE items, flag 
violations in real-time, and automatically save screenshots of any 
compliance violations detected.

## Detected Classes (11 total)

| ID | Class | ID | Class |
|----|-------|----|-------|
| 0 | Hairnet | 6 | Headset |
| 1 | No_Hairnet | 7 | Gloves |
| 2 | Mask | 8 | No_Gloves |
| 3 | No_Mask | 9 | Shoes |
| 4 | Uniform | 10 | No_Shoes |
| 5 | No_Uniform | | |

## Team & Roles

This was a 3-person team project. Each member annotated a separate 
supervisor-provided video for their assigned PPE classes:

- **Fahimah** — Hairnet, No_Hairnet, Mask, No_Mask
- **Arathi** — Uniform, No_Uniform, Headset
- **Fawaz** — Gloves, No_Gloves, Shoes, No_Shoes

## Pipeline

1. **Annotation** — CVAT (cvat.ai), bounding boxes, Track mode with 
   keyframe interpolation
2. **Export** — YOLO 1.1 format, class IDs remapped to match a shared 
   master list across all 3 teammates
3. **Frame extraction** — Python + OpenCV, matched to CVAT frame numbering
4. **Dataset merge** — Combined ~3,500 images from 3 videos into one 
   unified dataset, 80/20 train/val split
5. **Training** — YOLOv8n, 30 epochs, trained on CPU
6. **Deployment** — Custom script draws bounding boxes with confidence 
   scores, color-codes violations (red) vs compliant (green), and 
   auto-saves screenshots of violations

## Results

Overall: **mAP50: 0.857, mAP50-95: 0.531**

| Class | mAP50 |
|-------|-------|
| Hairnet | 0.968 |
| No_Hairnet | 0.993 |
| Mask | 0.780 |
| Uniform | 0.988 |
| Headset | 0.944 |
| Gloves | 0.483 |
| No_Gloves | 0.713 |
| Shoes | 0.986 |

## Known Limitations

- **No_Uniform, No_Mask, No_Shoes, No_Headset** had zero or very few 
  training examples, as the source videos showed generally compliant 
  kitchen staff. This is a data availability limitation, not a model 
  training issue — additional footage with actual violations would be 
  needed to properly train and validate these specific classes.
- **Gloves** detection is comparatively weaker than other classes 
  (mAP50 0.48), likely due to smaller object size and higher visual 
  variability (hand movement/angles) compared to more stable regions 
  like the head or torso.

## Scripts

- `extract_frames.py` — extracts video frames as JPG images
- `organize_dataset.py` — builds YOLO-format train/val folder structure
- `merge_datasets.py` — combines multiple teammates' datasets into one
- `verify_labels_full.py` — visual verification tool to catch annotation 
  gaps before training
- `detect_ppe_compliance.py` — final deployment script: runs the trained 
  model on a video, draws detections, flags and screenshots violations

## Tools Used

- CVAT (annotation)
- Python, OpenCV
- YOLOv8 (Ultralytics)