# Model card: Wildlife & Fire Detector (YOLOv8s)

| | |
|---|---|
| **File** | `weights/best.pt` (22.5 MB) |
| **Architecture** | YOLOv8s, 11.1 M parameters, 28.5 GFLOPs |
| **Task** | Object detection (in practice, image-level classification; see [Limitations](#limitations)) |
| **Classes (11)** | `bear` `deer` `duck` `fox` `parrot` `rabbit` `raccoon` `red_panda` `squirrel` `tiger` `fire` |
| **Input** | 640 × 640 RGB |
| **Framework** | Ultralytics 8.4.14, PyTorch 2.10 (CUDA 12.8) |
| **Companion model** | `weights/yolov8n.pt`: stock COCO YOLOv8n, used only for class 0 (`person`) |

## Intended use

- Decision support for forest and wildlife monitoring: fire early warning, species logging and intrusion alerts from fixed cameras.
- Academic / capstone demonstration.

**Not intended for** fully autonomous decisions (for example dispatching responders without a human check), or for identifying individual people.

## Data

A custom dataset of 11 classes in YOLO format, split 85 / 15 at random (`random_state=42`).

| Split | Images / boxes |
|---|---|
| Train | 6,074 |
| Validation | 1,073 |
| **Total** | **7,147** |

Training boxes per class:

| bear | deer | duck | fox | parrot | rabbit | raccoon | red_panda | squirrel | tiger | fire |
|---|---|---|---|---|---|---|---|---|---|---|
| 273 | 447 | 492 | 364 | 473 | 264 | 267 | 284 | 368 | 257 | **2,585** |

The raw dataset is not stored in this repository because of its size. See [TRAINING.md](TRAINING.md).

## Training setup

| Hyper-parameter | Value |
|---|---|
| Initial weights | `yolov8s.pt` (COCO-pretrained) |
| Epochs | 60 (early-stopping patience 15) |
| Image size | 640 |
| Batch size | 16 |
| Optimiser | AdamW, `lr0 = 0.001` |
| Hardware | NVIDIA A100 (MIG 3g.20gb slice) |
| Wall time | 0.87 h (YOLOv8s), 0.61 h (YOLOv8n) |
| Best epoch | 57 (YOLOv8s), 41 (YOLOv8n, early-stopped at 56) |

## Results (validation set, 1,073 images)

### Model comparison

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference (A100) |
|---|---|---|---|---|---|
| YOLOv8n | 0.966 | 0.939 | 0.984 | 0.983 | 0.7 ms |
| **YOLOv8s** | **0.979** | **0.967** | **0.992** | **0.992** | 1.3 ms |

### Per-class results (YOLOv8s vs YOLOv8n)

| Class | Val images | P (s) | R (s) | mAP50-95 (s) | R (n) | mAP50-95 (n) |
|---|---|---|---|---|---|---|
| bear | 60 | 0.982 | 0.921 | 0.990 | 0.848 | 0.963 |
| deer | 74 | 0.981 | 1.000 | 0.994 | 0.959 | 0.986 |
| duck | 92 | 0.986 | 0.967 | 0.991 | 0.935 | 0.982 |
| fox | 60 | 1.000 | 0.938 | 0.994 | 0.900 | 0.976 |
| parrot | 73 | 0.986 | 0.986 | 0.988 | 0.973 | 0.992 |
| rabbit | 52 | 1.000 | 0.948 | 0.987 | 0.852 | 0.963 |
| raccoon | 53 | 0.951 | 0.943 | 0.987 | 0.943 | 0.981 |
| red_panda | 42 | 0.930 | 1.000 | 0.995 | 1.000 | 0.994 |
| squirrel | 61 | 0.983 | 0.938 | 0.993 | 0.918 | 0.985 |
| tiger | 43 | 0.974 | 1.000 | 0.993 | 1.000 | 0.995 |
| fire | 463 | 1.000 | 1.000 | 0.995 | 1.000 | 0.995 |

The weakest classes are **bear** (recall 0.92) and the visually similar **fox / squirrel / rabbit** group. Fire is near-perfect, helped by its large share of the data.

![Training curves](images/training_curves.png)

![Confusion matrix](images/confusion_matrix.png)

## Limitations

1. **Whole-image labels.** Every label box covers the full image: centre (0.5, 0.5), size 1.0 × 1.0 (see `images/label_distribution.jpg`). The model has learned *which class is in the image*, not *where the object is*. This explains three things:
   - mAP@0.5 ≈ mAP@0.5:0.95. Predicting a full-frame box is trivially "precise" when the ground truth is also full-frame.
   - In the demo, boxes often cover the whole frame instead of fitting the animal.
   - The scores above are **optimistic** for real detection use.
2. **One object per image** during training, so crowded scenes are out of distribution.
3. **Fire is over-represented** (about 43 % of labels).
4. **No out-of-distribution test set** (night/IR, camera-trap angles, smoke without flame, sunsets and other fire look-alikes).

## Recommended next steps

1. Re-annotate with tight boxes (Roboflow / CVAT / Label Studio), including some multi-object images.
2. Add hard negatives: sunsets, orange foliage, campfires and street lights for fire; dogs and cats for the animal classes.
3. Hold out a test set from different sources or cameras, and report on it rather than on the validation set.
4. Rebalance the classes (oversample animals or undersample fire) and compare the per-class recall.
