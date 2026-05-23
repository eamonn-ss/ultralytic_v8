import os
import sys

# project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
# sys.path.append(project_root)
from ultralytics import YOLO
import cv2

class HoleObDet:
    def __init__(self, model_path):
        self.hole_det_model = YOLO(model_path)

    def pre(self, rgb_img, label_id = None):
        # 模型预测
        hole_det_res = self.hole_det_model(rgb_img, save=False)
        
        hole_boxes = hole_det_res[0].boxes.data.cpu().numpy().tolist()

        if label_id is None:
            if len(hole_boxes) > 0:
                lamp_box = hole_boxes[0]
                u1, v1, u2, v2 = map(int, lamp_box[:4])
                return [u1, v1, u2, v2]
            return None
        else:
            for i in range(len(hole_boxes)):
                lamp_box = hole_boxes[i]
                if lamp_box[-1] == label_id:
                    u1, v1, u2, v2 = map(int, lamp_box[:4])
                    return [u1, v1, u2, v2]
            else:
                return None

ss = HoleObDet('/home/ss/git/ultralytics/obj_v2_1.pt')
img_path = '/home/ss/git/ultralytics/1729823893_21.png'
img = cv2.imread(img_path)
res = ss.pre(img)
print(res)
