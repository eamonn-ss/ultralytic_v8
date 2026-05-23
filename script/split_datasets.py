import os
import shutil
import random

# 原始数据集路径
data_dir = "/home/ss/hole"
images_dir = os.path.join(data_dir, "images")
labels_dir = os.path.join(data_dir, "labels")

# 目标路径
output_dir = "/home/ss/ss/dataset"
train_images_dir = os.path.join(output_dir, "train/images")
train_labels_dir = os.path.join(output_dir, "train/labels")
val_images_dir = os.path.join(output_dir, "val/images")
val_labels_dir = os.path.join(output_dir, "val/labels")

# 创建新目录
for folder in [train_images_dir, train_labels_dir, val_images_dir, val_labels_dir]:
    os.makedirs(folder, exist_ok=True)

# 获取所有图片文件（支持 .jpg 和 .png）
image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png'))]
random.shuffle(image_files)  # 打乱数据顺序

# 计算划分索引
train_size = int(0.8 * len(image_files))
train_files = image_files[:train_size]
val_files = image_files[train_size:]

# 复制文件函数
def copy_files(file_list, src_images, src_labels, dest_images, dest_labels):
    for file_name in file_list:
        base_name = os.path.splitext(file_name)[0]  # 去掉扩展名
        image_src = os.path.join(src_images, file_name)
        label_src = os.path.join(src_labels, base_name + ".txt")

        image_dest = os.path.join(dest_images, file_name)
        label_dest = os.path.join(dest_labels, base_name + ".txt")

        if os.path.exists(image_src):
            shutil.copy(image_src, image_dest)
        if os.path.exists(label_src):
            shutil.copy(label_src, label_dest)

# 复制训练集和验证集
copy_files(train_files, images_dir, labels_dir, train_images_dir, train_labels_dir)
copy_files(val_files, images_dir, labels_dir, val_images_dir, val_labels_dir)

print("数据集划分完成！")
