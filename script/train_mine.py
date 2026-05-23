# from ultralytics import YOLO

# # Create a new YOLO model from scratch
# model = YOLO("yolov8n.yaml")

# # Load a pretrained YOLO model (recommended for training)
# model = YOLO("yolov8n.pt")

# # Train the model using the 'coco8.yaml' dataset for 3 epochs
# results = model.train(data="coco8.yaml", epochs=3)

# Evaluate the model's performance on the validation set
# results = model.val()

# Perform object detection on an image using the model
# results = model("https://ultralytics.com/images/bus.jpg")

# Export the model to ONNX format
# success = model.export(format="onnx")

# When the training is interrupted, you can resume it by 
# specifying the path to the previously saved last.pt file 
# and setting the resume parameter to True

# model = YOLO("runs/detect/train/weights/last.pt")
# results = model.train(data="coco8.yaml", epochs=3, resume=True)

import warnings
from ultralytics import YOLO

warnings.filterwarnings('ignore')

if __name__ == '__main__':
    # 创建自定义模型
    model = YOLO('ultralytics/cfg/models/11/yolo11-C3k2_SHSA.yaml')
    # 加载 yolo.pt 的权重（部分兼容）
    # model.load('yolo11n.pt')  # loading pretrain weights
    model.train(data='/path/to/your/yolo.yaml',
                cache=False,
                imgsz=640,
                epochs=200,
                batch=16,
                workers=0,
                device='0',
                optimizer='SGD',  # using SGD
                project='runs/train',
                name='exp',
                )