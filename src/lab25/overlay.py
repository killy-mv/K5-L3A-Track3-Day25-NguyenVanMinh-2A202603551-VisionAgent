"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    return [round(float(v) * dimension / 1000)
            for v, dimension in zip(box, (img_w, img_h, img_w, img_h))]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as source:
        im = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(im)
    width, height = im.size
    stroke = max(3, round(min(width, height) * 0.008))
    font = ImageFont.load_default(size=max(12, round(min(width, height) * 0.025)))

    def label(text, x, y, color):
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tw, th = right - left, bottom - top
        x = max(0, min(x, width - tw - 6))
        y = max(0, min(y, height - th - 6))
        draw.rectangle((x, y, x + tw + 5, y + th + 5), fill=(0, 0, 0))
        draw.text((x + 3 - left, y + 2 - top), text, font=font, fill=color)

    for box, color, name in ((gold_box, GOLD_COLOR, "GOLD"),
                              (pred_box, PRED_COLOR, "PRED")):
        if box is None or box == []:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, width, height)
        coords = (max(0, min(x1, width - 1)), max(0, min(y1, height - 1)),
                  max(0, min(x2, width - 1)), max(0, min(y2, height - 1)))
        # Nested outlines preserve visibility even for coincident boxes.
        if name == "GOLD":
            draw.rectangle(coords, outline=color, width=stroke * 2)
        else:
            draw.rectangle(coords, outline=color, width=stroke)
        label(name, coords[0], coords[1] - 24 if name == "GOLD" else coords[3] + 2, color)
    if caption:
        label(caption, 0, 0, (255, 255, 255))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")
    return out_path
