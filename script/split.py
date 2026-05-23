import os
import cv2
import numpy as np


def img2sobel(source_path, target_path):
    # 确保目标文件夹存在
    if not os.path.exists(target_path):
        os.makedirs(target_path)

    files = os.listdir(source_path)
    for file in files:
        if file.endswith("_sobel.jpg"):
            file_path = os.path.join(source_path, file)
            os.remove(file_path)  # 删除文件
        if file.endswith(".jpg"):
            # 读取图像
            img_path = os.path.join(source_path, file)
            image = cv2.imread(img_path)
            if image is None:
                print(f"Error: Could not read image {file}")
                continue

            # 转换为灰度图
            img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Sobel边缘检测
            sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
            sobel_combined = cv2.magnitude(sobel_x, sobel_y)  # 计算梯度幅值
            sobel_combined = np.uint8(sobel_combined)

            # 保存图像（保留原文件名）
            img_name = os.path.splitext(file)[0]  # 去掉扩展名
            output_path = os.path.join(target_path, f"{img_name}.jpg")
            cv2.imwrite(output_path, sobel_combined)


source_path = "video1/video_20250625_083104"  # 源文件夹路径
target_path = "video1/video_20250625_083104"  # 目标文件夹路径（建议不同，避免覆盖）
img2sobel(source_path, target_path)