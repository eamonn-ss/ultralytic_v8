import cv2
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
source = ["image1.png", "image2.png"]
img = [cv2.imread(image_path) for image_path in source]
results = model.predict(source=source, show=True, project='runs/detect_img', name='exp', save=False)
result = results[0]
