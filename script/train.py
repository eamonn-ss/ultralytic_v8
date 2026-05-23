from ultralytics import YOLO

if __name__ == '__main__':
    # ==================== Model Loading Options ====================

    # Option 1: Load model architecture only (no pretrained weights)
    # model = YOLO("yolov8n-seg.yaml")

    # Option 2: Load model architecture and then load pretrained weights
    # model = YOLO("yolov8n-seg.yaml").load("yolov8n-seg.pt")

    # Option 3 (Recommended): Load model with pretrained weights 
    # (auto-detects architecture)
    model = YOLO('yolov8n.pt')

    # Option 4 (Alternative): Use RT-DETR model instead of YOLO
    # from ultralytics import RTDETR
    # model = RTDETR("rtdetr-l.pt")

    # ==================== Start Training ====================

    results = model.train(
        data="/path/to/your/yolo.yaml",  # Path to dataset config
        epochs=1000,           # Number of training epochs
        imgsz=640,             # Input image size
        device="0",            # GPU device index (e.g., "0" for GPU 0)
        batch=8                # Batch size
    )


# Export the model to ONNX format (you can specify other formats as needed)
# model.export(format="engine", device="cuda:0")
# model.export(format="engine", half=False, device="cuda:0")
# yolo export model=9173.pt format=engine imgsz=640 half=True device=0

