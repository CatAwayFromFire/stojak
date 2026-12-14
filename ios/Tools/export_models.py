"""Eksportuje wagi YOLO11 do Core ML (.mlpackage) dla aplikacji StojakTracker.

Uzycie (z aktywnym venv z `ultralytics` i `coremltools`):
    python Tools/export_models.py StojakTracker/Resources
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)

# (wagi, nazwa paczki zgodna z DetectionModel.resourceName)
MODELS = [
    ("yolo11x-pose.pt", "yolo11x-pose"),
    ("yolo11m-pose.pt", "yolo11m-pose"),
    ("yolo11x.pt", "yolo11x"),
]

for weights, name in MODELS:
    target = OUT / f"{name}.mlpackage"
    if target.exists():
        print(f"SKIP {name} (exists)")
        continue
    print(f"=== Exporting {weights} ===", flush=True)
    model = YOLO(weights)
    exported = model.export(format="coreml", imgsz=640, half=True, nms=False)
    shutil.move(str(exported), str(target))
    print(f"DONE {name} -> {target}", flush=True)
