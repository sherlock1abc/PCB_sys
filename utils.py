import cv2
import numpy as np
import pandas as pd
import streamlit as st

# 调色板 (B, G, R)，高饱和，适合标注在深浅背景上
COLORS = [
    (60, 76, 231),     # 红
    (80, 175, 76),     # 绿
    (232, 158, 33),    # 蓝
    (23, 200, 245),    # 橙
    (200, 105, 180),   # 紫
    (190, 210, 50),    # 青
    (30, 130, 255),    # 橙红
    (120, 220, 140),   # 浅绿
    (255, 160, 120),   # 天蓝
    (60, 60, 220),     # 深红
    (200, 200, 60),    # 浅青
    (240, 130, 240),   # 粉紫
]

def draw_boxes(image, boxes, classes, confs, class_names):
    """
    在图像上绘制检测框。

    采用双层描边（外深内亮）+ 带底色的标签，在深浅背景上都清晰可读。
    框色按类别区分，避免全部同色难以分辨。
    """
    if boxes is None or len(boxes) == 0:
        return image

    boxes = boxes.astype(np.int32)
    h, w = image.shape[:2]

    # 标签字号随图片尺寸自适应，避免大图上字太小
    scale = max(min(w, h) / 1000.0, 0.45)
    font_scale = 0.75 * scale + 0.35
    font_thickness = max(int(round(1.2 * scale)), 1)
    line_thickness = max(int(round(2.5 * scale)), 1)

    for i, box in enumerate(boxes):
        cls_id = int(classes[i])
        conf = float(confs[i])
        label = f"{class_names[cls_id]} {conf:.2f}"
        x1, y1, x2, y2 = map(int, box)

        color = COLORS[i % len(COLORS)]

        # 外侧深色描边 + 内侧亮色线，形成描边感
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), thickness=line_thickness + 2)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=line_thickness)

        # 四个角加粗，视觉上更像瞄准框
        corner = max(int((x2 - x1) * 0.12), 8)
        for (cx, cy, dx, dy) in [
            (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
        ]:
            cv2.line(image, (cx, cy), (cx + dx * corner, cy), color, line_thickness + 2)
            cv2.line(image, (cx, cy), (cx, cy + dy * corner), color, line_thickness + 2)

        # 标签背景：优先放框上方，顶部空间不足时放进框内
        (tw, th), base = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        pad = max(int(3 * scale), 2)
        box_h = th + base + pad * 2
        bg_top = y1 - box_h
        if bg_top < 0:               # 顶部放不下，塞进框内
            bg_top = y1
        bg_left = min(x1, max(w - tw - pad * 2, 0))
        cv2.rectangle(image, (bg_left, bg_top), (bg_left + tw + pad * 2, bg_top + box_h), color, -1)
        cv2.putText(
            image, label, (bg_left + pad, bg_top + th + pad),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA
        )

    return image

def parse_results(results, class_names, inference_time):
    """
    解析 YOLO 结果并返回 DataFrame
    """
    data = []
    target_count = 0

    if len(results) > 0:
        result = results[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        target_count = len(boxes)

        for i in range(target_count):
            x1, y1, x2, y2 = boxes[i]
            # 确保坐标顺序正确
            x_min, x_max = sorted([x1, x2])
            y_min, y_max = sorted([y1, y2])

            data.append({
                "目标编号": i + 1,
                "类别": class_names[int(classes[i])],
                "置信度": f"{confs[i]:.4f}",
                "Xmin": int(x_min),
                "Xmax": int(x_max),
                "Ymin": int(y_min),
                "Ymax": int(y_max)
            })

    df = pd.DataFrame(data)

    # 没有检测到目标时返回空 DataFrame，显示逻辑交给 app.py 处理
    if df.empty:
        return pd.DataFrame(columns=["目标编号", "类别", "置信度", "Xmin", "Xmax", "Ymin", "Ymax"])

    return df

# ==========================================
# 新增算法：PCB区域分割与裁剪
# ==========================================
def crop_pcb_components(original_img, results, class_names, padding_ratio=0.4, min_conf=0.3):
    """
    根据检测结果分割PCB区域，确保包含器件及两侧焊锡
    :param original_img: 原始BGR图像 (numpy array)
    :param results: YOLO推理结果对象
    :param class_names: 类别名称列表 (修复了这里缺少参数的报错)
    :param padding_ratio: 扩展系数，基于器件高度向外扩展，用于覆盖焊点
    :param min_conf: 最低置信度阈值
    :return: 包含裁剪区域图片的列表 [(crop_img, label, confidence), ...]
    """
    h, w, _ = original_img.shape
    crops = []

    if len(results) == 0:
        return crops

    result = results[0]
    # 获取数据
    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()

    for i in range(len(boxes)):
        conf = confs[i]
        if conf < min_conf:
            continue

        cls_id = int(classes[i])
        label_name = class_names[cls_id]
        x1, y1, x2, y2 = map(int, boxes[i])

        # --- 核心算法：计算扩展区域 ---
        # 计算器件中心
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        # 计算器件宽高的扩展量 (padding)
        # 焊锡通常在器件两侧，所以我们需要基于高度或宽度向外扩充
        box_h = y2 - y1
        box_w = x2 - x1

        # 动态计算扩展像素：器件越高，焊盘通常越大，所以按比例扩展
        # 这里不再强制resize到640x640，而是保持原图的高清比例
        pad_x = int(box_h * padding_ratio)
        pad_y = int(box_h * 0.2) # 垂直方向稍微切一点即可

        # 计算新的坐标，并确保不超出图像边界
        new_x1 = max(0, center_x - box_w//2 - pad_x)
        new_x2 = min(w, center_x + box_w//2 + pad_x)
        new_y1 = max(0, y1 - pad_y)
        new_y2 = min(h, y2 + pad_y)

        # 裁剪图像
        crop_img = original_img[new_y1:new_y2, new_x1:new_x2]

        # 只有当裁剪出的图像有效时才加入列表
        if crop_img.size > 0:
            crops.append((crop_img, label_name, conf))

    return crops
