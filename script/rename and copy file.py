import os
import shutil


def rename_and_copy_files(src_folder, dst_folder, new_name_prefix="file"):
    os.makedirs(dst_folder, exist_ok=True)
    img_files = []
    json_files = []  
    for file in os.listdir(src_folder):
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
            img_files.append(file)
        elif file.lower().endswith('.json'):
            json_files.append(file)
    img_files.sort()
    json_files.sort()
    if len(img_files) != len(json_files):
        print(f"警告: 图片文件数量({len(img_files)})和JSON文件数量({len(json_files)})不匹配")
    start_id = len(os.listdir(dst_folder)) / 2 + 1.0
    file_pairs = list(zip(img_files, json_files))
    for i, (img_file, json_file) in enumerate(file_pairs, start=int(start_id)):
        img_ext = os.path.splitext(img_file)[1]
        json_ext = os.path.splitext(json_file)[1]
        new_img_name = f"{new_name_prefix}_{i}{img_ext}"
        new_json_name = f"{new_name_prefix}_{i}{json_ext}"
        src_img_path = os.path.join(src_folder, img_file)
        src_json_path = os.path.join(src_folder, json_file)
        dst_img_path = os.path.join(dst_folder, new_img_name)
        dst_json_path = os.path.join(dst_folder, new_json_name)
        shutil.copy2(src_img_path, dst_img_path)
        shutil.copy2(src_json_path, dst_json_path)     
        print(f"已处理: {img_file} 和 {json_file} -> {new_img_name} 和 {new_json_name}") # noqa


if __name__ == "__main__":

    source_folder = "src_path"
    destination_folder = "des_path"
    rename_and_copy_files(source_folder, destination_folder, "data")
