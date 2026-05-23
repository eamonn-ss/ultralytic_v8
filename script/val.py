from ultralytics import YOLO

model = YOLO("runs/train/yolov8n_hole/weights/best.pt")  # Load best checkpoint

# No gradient updates will be made to the model, it is only used to evaluate
results = model.val(
    data="/path/to/your/yolo.yaml",
    imgsz=640,
    batch=8,
    device="0"
)

# Print mAP and other stats
print(results.box)
