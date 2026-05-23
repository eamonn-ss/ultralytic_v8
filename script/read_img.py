import os
import shutil

# 源文件夹路径
source_path = "datasets/hole_500_img"
# 目标文件夹路径
destination_path = "datasets/hole_500_img_copy"  # 你可以修改为你想要的文件夹名称

# 确保目标文件夹存在
os.makedirs(destination_path, exist_ok=True)

# 获取源文件夹中的所有文件
imgs = os.listdir(source_path)

# 筛选出PNG文件并复制到新文件夹
for img in imgs:
    if img.lower().endswith('.png'):  # 检查文件扩展名是否为.png（不区分大小写）
        src_file = os.path.join(source_path, img)
        dst_file = os.path.join(destination_path, img)
        shutil.copy2(src_file, dst_file)  # 复制文件并保留元数据
        print(f"已复制: {img}")

print("所有PNG文件复制完成！")