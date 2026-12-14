#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${REPO_ROOT}/ios/StojakTracker/Resources"
TARGET_PKG="${OUT_DIR}/YOLOv8n.mlpackage"

mkdir -p "${OUT_DIR}"

cd "${REPO_ROOT}"

uv run --python 3.11 \
  --with "ultralytics" \
  --with "coremltools" \
  --with "torch<2.6" \
  --with "torchvision<0.21" \
  python -c '
from ultralytics import YOLO
import coremltools as ct
import os, shutil

model = YOLO("yolov8n.pt")
exported = model.export(format="coreml", imgsz=320, nms=True)
print("Exported:", exported)

target = "ios/StojakTracker/Resources/YOLOv8n.mlpackage"
if os.path.exists(target):
    shutil.rmtree(target)
shutil.move(str(exported), target)

mlmodel = ct.models.MLModel(target)
spec = mlmodel.get_spec()
print("Inputs:", [(i.name, i.type.WhichOneof("Type")) for i in spec.description.input])
print("Outputs:", [(o.name, o.type.WhichOneof("Type")) for o in spec.description.output])
print("Labels count:", len(spec.neuralNetworkClassifier.labelProbabilityLayerName) if spec.WhichOneof("Type") == "neuralNetworkClassifier" else "pipeline/other")
if spec.WhichOneof("Type") == "pipeline":
    print("Pipeline models:", [m.WhichOneof("Type") for m in spec.pipeline.models])
'
