# Reproducing training

Everything below mirrors [`notebooks/training.ipynb`](../notebooks/training.ipynb), which holds the original run with all of its outputs.

## 1. Environment

```bash
pip install -r requirements-train.txt
# For a GPU, install a CUDA build of PyTorch first: https://pytorch.org/get-started/locally/
```

## 2. Dataset layout

The dataset is **not** committed (it is too large for git). Place it here, in YOLO format:

```
wildlife_fire_dataset/
└── train/
    ├── images/   # *.jpg / *.png
    └── labels/   # one *.txt per image: "<class_id> <cx> <cy> <w> <h>" (normalised 0-1)
```

Class IDs:

| ID | Class | ID | Class |
|---|---|---|---|
| 0 | bear | 6 | raccoon |
| 1 | deer | 7 | red_panda |
| 2 | duck | 8 | squirrel |
| 3 | fox | 9 | tiger |
| 4 | parrot | 10 | fire |
| 5 | rabbit | | |

## 3. Split (85 / 15)

The notebook copies files into `wildlife_fire_dataset/split/{train,val}/{images,labels}` with `sklearn.model_selection.train_test_split(test_size=0.15, random_state=42)`. It then writes `data.yaml`:

```yaml
path: wildlife_fire_dataset/split
train: train/images
val: val/images
names: [bear, deer, duck, fox, parrot, rabbit, raccoon, red_panda, squirrel, tiger, fire]
```

## 4. Train

```python
from ultralytics import YOLO

model = YOLO("yolov8s.pt")          # or "yolov8n.pt" for the lighter model
model.train(
    data="data.yaml",
    epochs=60,
    imgsz=640,
    batch=16,
    patience=15,
    optimizer="AdamW",
    lr0=0.001,
    project="wildlife_project",
    name="yolov8s_model",
    save_period=5,
    pretrained=True,
    workers=8,
)
```

Or from the command line:

```bash
yolo detect train data=data.yaml model=yolov8s.pt epochs=60 imgsz=640 batch=16 \
     patience=15 optimizer=AdamW lr0=0.001 project=wildlife_project name=yolov8s_model
```

On an A100 slice this takes about 50 minutes for YOLOv8s and about 35 minutes for YOLOv8n.

## 5. Evaluate

```bash
yolo detect val model=wildlife_project/yolov8s_model/weights/best.pt data=data.yaml
```

The plots (`results.png`, `confusion_matrix*.png`, `PR_curve.png` and others) are saved next to the weights.

## 6. Use the new weights

Copy the new `best.pt` into `weights/best.pt`, then run:

```bash
python final_demo.py --source assets/test_image.png
```
