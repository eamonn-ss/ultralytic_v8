import cv2

import cv2

# def draw_box_and_sampling_lines(color_frame, box, line=(80, 100, 120)):
#     H, W, _ = color_frame.shape

#     # 先画感兴趣区域（ROI框）
#     x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
#     cv2.rectangle(color_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)  # 蓝色框表示ROI

#     # 裁剪出ROI区域的宽度和高度
#     roi_width = x2 - x1
#     roi_height = y2 - y1

#     # 画左边采样线（相对于ROI）
#     for l in line:
#         if l < roi_width:  # 确保线在ROI内部
#             col = x1 + l
#             cv2.line(color_frame, (col, y1), (col, y2), (0, 255, 0), 2)  # 绿色线
#             cv2.putText(color_frame, f"L{l}", (col-20, y1+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

#     # 画右边采样线（相对于ROI）
#     for l in line:
#         if l < roi_width:  # 确保线在ROI内部
#             col = x2 - l
#             cv2.line(color_frame, (col, y1), (col, y2), (0, 0, 255), 2)  # 红色线
#             cv2.putText(color_frame, f"R{l}", (col-20, y1+40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

#     return color_frame

# import cv2

# def draw_sampling_mask(color_frame, box, line=(80, 100, 120)):
#     H, W, _ = color_frame.shape

#     # 先画感兴趣区域
#     x1, y1, x2, y2 = box
#     cv2.rectangle(color_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)  # 蓝色框

#     roi_width = x2 - x1
#     roi_height = y2 - y1
#     h_half = roi_height // 2  # 上半部分高度

#     # 涂抹左边采样列
#     for l in line:
#         if l < roi_width:
#             col = x1 + l
#             color_frame[y1:y1+h_half, col-1:col+1] = (0, 255, 0)  # 绿色涂抹

#     # 涂抹右边采样列
#     for l in line:
#         if l < roi_width:
#             col = x2 - l
#             color_frame[y1:y1+h_half, col-1:col+1] = (0, 0, 255)  # 红色涂抹

#     return color_frame

# img = cv2.imread("image0.jpg")
# img_with_mask = draw_sampling_mask(img.copy(), box=[0, 308, 639, 480])
# cv2.imshow("Sampling Mask", img_with_mask)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
import cv2
import numpy as np

def draw_sampling_area(color_frame, box, line=(80, 100, 120)):
    overlay = color_frame.copy()
    output = color_frame.copy()
    H, W, _ = color_frame.shape

    # 取ROI区域
    x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
    roi_width = x2 - x1
    roi_height = y2 - y1
    h_half = int(roi_height / 2)

    # 左边区域（绿色半透明）
    for l in line:
        if l < roi_width:
            col = x1 + l
            cv2.rectangle(overlay, (col-2, y1), (col+2, y1+h_half), (0, 255, 0), -1)

    # 右边区域（红色半透明）
    for l in line:
        if l < roi_width:
            col = x2 - l
            cv2.rectangle(overlay, (col-2, y1), (col+2, y1+h_half), (0, 0, 255), -1)

    # 合成图，alpha=0.4让涂抹区域半透明
    alpha = 0.4
    cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)

    # 最后画出整个ROI边框
    cv2.rectangle(output, (x1, y1), (x2, y2), (255, 0, 0), 2)

    return output
img = cv2.imread("image6.jpg")
img_with_area = draw_sampling_area(img.copy(), box=[0, 308, 639, 480])
cv2.imshow("Sampling Areas", img_with_area)
cv2.waitKey(0)
cv2.destroyAllWindows()

# img_with_lines = draw_sampling_mask(img.copy(), box=[0, 308, 639, 480])
# cv2.imshow("ROI with Sampling Lines", img_with_lines)
# cv2.imwrite("color_img_1.jpg",img_with_lines)
# cv2.waitKey(0)
# cv2.destroyAllWindows()