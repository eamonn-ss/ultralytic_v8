from ultralytics import SAM
import cv2
import numpy as np
# 1. 加载模型（确保 sam_b.pt 已下载）
model = SAM("sam_b.pt")

# 2. 模型信息（可选）
model.info()

# 3. 输入图像路径
image_path = "ultralytics/assets/zidane.jpg"

# # 4. 多个前景点提示同一个目标
points = [[100, 370],[550,370]]  # 两个前景点
labels = [1,1]                    # 前景标签

# # 5. 执行推理
# # 每个元素是一个图像的分割结果，类型通常是 ultralytics.engine.results.Results
results = model(image_path, points=points, labels=labels,save=True)[0]
# print(results)
# results = model(image_path,save = True)
# print(len(results))
# res = results[0]
# # res.show()
# res_m = res.masks.data.cpu().numpy()
# print(np.shape(res_m))
# cv2.imshow("mask", res_m[0].astype("uint8") * 255) 
# cv2.waitKey(0)
# cv2.destroyAllWindows()
results.save("mask.png")
print(len(results))
for re in results:
    img = np.copy(re.orig_img)
    for ci,c in enumerate(re):
        mask  = np.zeros((re.orig_shape[0],re.orig_shape[1]),np.uint8)
        contour = c.masks.xy.pop().astype(np.int32).reshape(-1,1,2)
        _ = cv2.drawContours(mask,[contour],-1,(255,255,255),cv2.FILLED)
        
    print(re.masks.xy)
print("end")
# 6. 显示分割结果
# results.show()  # 使用默认窗口展示结果

# 7. 保存分割结果
# results.save(filename="output_mask.jpg")

# 8. 如果需要单独访问 mask 或可视化细节
# mask = results[0].masks.data[0].cpu().numpy()  # 获取第一张图像的第一层 mask
# cv2.imshow("Mask", mask.astype("uint8") * 255)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
