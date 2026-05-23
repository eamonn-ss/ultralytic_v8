from ultralytics import SAM
import cv2
import numpy as np

# 1. 加载模型并分割图像
model = SAM("sam2_b.pt")
source = "ultralytics/assets/bus.jpg"
results = model(source=source)[0]  # 取出第一个推理结果
results.save("bus_masks.png")
img = cv2.imread(source)

# 2. 提取每个对象的掩膜、边界框和轮廓
objects_to_track = []
for re in results:
    img = np.copy(re.orig_img)
    for c in re:
        mask = np.zeros((re.orig_shape[0], re.orig_shape[1]), np.uint8)
        if not c.masks.xy:
            continue
        contour = c.masks.xy.pop().astype(np.int32).reshape(-1, 1, 2)
        cv2.drawContours(mask, [contour], -1, (255, 255, 255), cv2.FILLED)

        objects_to_track.append({
            "mask": mask,
            "box": c.boxes.xyxy.tolist().pop(),
            "contour": contour
        })

# 3. 定义点击事件回调
tracked_objects = []
skipped_indices = []

def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN:
        closest_dist = float("inf")
        selected_obj = None

        for obj in objects_to_track:
            if obj["mask"][y, x] == 255:
                dist = cv2.pointPolygonTest(obj["contour"], (x, y), True)
                if dist < closest_dist:
                    closest_dist = dist
                    selected_obj = obj

        if selected_obj is not None:
            print("Object selected.")
            tracked_objects.append(selected_obj)

# 4. 显示所有轮廓及说明文本
combined_mask_img = np.copy(img)
for obj in objects_to_track:
    cv2.drawContours(combined_mask_img, [obj["contour"]], -1, (0, 255, 0), 2)

next_mesh_name = 123
overlay = combined_mask_img.copy()
dialog_text = (
    f"Next object to select: {next_mesh_name}\n"
    "Instructions:\n"
    "- Click on the object to select.\n"
    "- Press 's' to skip the current object.\n"
    "- Press 'c', 'enter', or 'space' to confirm selection.\n"
    "- Press 'r' to redo mask selection.\n"
    "- Press 'q' to quit.\n"
) # 文字提示块，告诉用户如何交互

# 把每一行文字分行绘制在图像左上角，y0 是起始高度，dy 是行距，白色文字，字体为 SIMPLEX
y0, dy = 30, 20
for i, line in enumerate(dialog_text.split("\n")):
    y = y0 + i * dy
    cv2.putText(overlay, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

# 5. 用户交互操作
cv2.namedWindow('click on objects to track')
cv2.imshow('click on objects to track', overlay)
cv2.setMouseCallback('click on objects to track', click_event)

while True:
    key = cv2.waitKey(0)
    if key == ord('r'):
        print("Redo mask selection.")
        break
    elif key == ord('s'):
        print("Skip current object.")
        skipped_indices.append(len(tracked_objects) + len(skipped_indices))
    elif key in [ord('q'), 27]:  # 27 = Esc
        print("Quitting mask selection.")
        break
    elif key in [ord('c'), 13, 32]:  # 'c', Enter, Space
        if tracked_objects:
            print("Confirmed selection.")
            break
        else:
            print("No objects selected. Redo mask selection.")

cv2.destroyAllWindows()
print(tracked_objects)
# 在确认后显示并保存最终选择的对象
if tracked_objects:
    final_img = np.copy(img)
    for idx, obj in enumerate(tracked_objects):
        cv2.drawContours(final_img, [obj["contour"]], -1, (0, 0, 255), 2)  # 红色描边
        box = np.int32(obj["box"])
        cv2.putText(final_img, f"Obj {idx+1}", (box[0], box[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    
    # final_mask = np.zeros_like(img[:, :, 0], dtype=np.uint8)
    # for obj in tracked_objects:
    #     final_mask = cv2.bitwise_or(final_mask, obj["mask"])
    binary_mask = np.zeros_like(img[:, :, 0], dtype=np.uint8)  # 单通道掩码
    for obj in tracked_objects:
        binary_mask = cv2.bitwise_or(binary_mask, obj["mask"])  # 合并所有对象掩码

    # masked_img = cv2.bitwise_and(img, img, mask=final_mask)
    
    # 显示最终结果
    cv2.imshow("Selected Objects", final_img)
    cv2.imwrite("selected_objects.png", final_img)
    # cv2.imshow("Masked Selected Objects", masked_img)
    # cv2.imwrite("masked_selected_objects.png", masked_img)
    cv2.imshow("Final Binary Mask", binary_mask)
    cv2.imwrite("final_binary_mask.png", binary_mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
