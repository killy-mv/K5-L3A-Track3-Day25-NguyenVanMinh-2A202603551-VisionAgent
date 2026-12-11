"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

import math

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order)
INFERRED_SCALE = 'norm1000'  # Measured on the three probe images.
INFERRED_ORDER = 'xyxy'  # Measured on the three probe images.


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if (not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in raw_box)):
        raise ValueError("raw_box must contain four finite numbers")
    if INFERRED_SCALE not in ("norm1000", "relative01", "absolute_pixels"):
        raise ValueError("coordinate convention has not been measured; run probe first")
    if INFERRED_ORDER == "xyxy":
        x1, y1, x2, y2 = map(float, raw_box)
    elif INFERRED_ORDER == "yxyx":
        y1, x1, y2, x2 = map(float, raw_box)
    else:
        raise ValueError("unknown coordinate order")
    if INFERRED_SCALE == "relative01":
        sx = sy = 1000.0
    elif INFERRED_SCALE == "absolute_pixels":
        if (type(img_w) not in (int, float) or type(img_h) not in (int, float)
                or not math.isfinite(img_w) or not math.isfinite(img_h)
                or img_w <= 0 or img_h <= 0):
            raise ValueError("image dimensions must be positive and finite")
        sx, sy = 1000.0 / img_w, 1000.0 / img_h
    else:
        sx = sy = 1.0
    xmin, xmax = sorted((x1 * sx, x2 * sx))
    ymin, ymax = sorted((y1 * sy, y2 * sy))
    return [round(max(0.0, min(1000.0, v)), 1) for v in (xmin, ymin, xmax, ymax)]
