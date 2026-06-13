from __future__ import annotations
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from database.models import FusedTarget

ROLE_COLORS = {
    "医护人员": (0, 255, 200),
    "隔离患者": (0, 50, 255),
    "未授权人员": (0, 200, 255),
    "行政人员": (200, 200, 0),
    "访客": (200, 150, 0),
}


@lru_cache(maxsize=8)
def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _draw_text(frame: np.ndarray, text: str, xy: tuple[int, int], color_bgr: tuple[int, int, int],
               size: int = 18, stroke: int = 2) -> np.ndarray:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    color_rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
    draw.text(
        xy,
        text,
        font=_load_font(size),
        fill=color_rgb,
        stroke_width=stroke,
        stroke_fill=(0, 0, 0),
    )
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def draw_targets(frame: np.ndarray, targets: list[FusedTarget]) -> np.ndarray:
    overlay = frame.copy()

    for target in targets:
        x1, y1, x2, y2 = [int(v) for v in target.bbox]
        color = ROLE_COLORS.get(target.identity.role, (0, 255, 200))

        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

        corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
        cv2.line(overlay, (x1, y1), (x1 + corner_len, y1), color, 3)
        cv2.line(overlay, (x1, y1), (x1, y1 + corner_len), color, 3)
        cv2.line(overlay, (x2, y1), (x2 - corner_len, y1), color, 3)
        cv2.line(overlay, (x2, y1), (x2, y1 + corner_len), color, 3)
        cv2.line(overlay, (x1, y2), (x1 + corner_len, y2), color, 3)
        cv2.line(overlay, (x1, y2), (x1, y2 - corner_len), color, 3)
        cv2.line(overlay, (x2, y2), (x2 - corner_len, y2), color, 3)
        cv2.line(overlay, (x2, y2), (x2, y2 - corner_len), color, 3)

        # 身份标签
        label = f"#{target.track_id} {target.identity.name}"
        dist_label = f"r={target.distance_m:.2f}m"

        dose = target.dose_rate_uSv_h
        if dose >= 1000.0:
            dose_label = f"H={dose / 1000.0:.2f} mSv/h"
        else:
            dose_label = f"H={dose:.1f} uSv/h"
        conf_label = f"ID={target.identity.confidence:.2f}/{target.identity.status[:4]}"

        label_y = y1 - 10 if y1 > 50 else y2 + 20
        overlay = _draw_text(overlay, label, (x1, label_y - 17), color, size=18)
        overlay = _draw_text(overlay, dist_label, (x1, label_y + 2), (200, 200, 200), size=15, stroke=1)
        overlay = _draw_text(overlay, dose_label, (x1, label_y + 19), (0, 200, 255), size=14, stroke=1)
        overlay = _draw_text(overlay, conf_label, (x1, label_y + 35), (180, 220, 255), size=13, stroke=1)

        if target.alert_level == "critical":
            cv2.rectangle(overlay, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 0, 255), 3)
        elif target.alert_level == "warning":
            cv2.rectangle(overlay, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 200, 255), 2)

    result = cv2.addWeighted(overlay, 0.9, frame, 0.1, 0)
    return result


def draw_hud(frame: np.ndarray, fps: float, target_count: int) -> np.ndarray:
    h, w = frame.shape[:2]

    # 右上角系统信息
    cv2.putText(frame, f"FPS:{fps:.0f}", (w - 100, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 1)
    cv2.putText(frame, f"N={target_count}", (w - 100, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 200), 1)

    # 四角装饰线
    cl = 40
    cv2.line(frame, (0, 0), (cl, 0), (0, 255, 200), 2)
    cv2.line(frame, (0, 0), (0, cl), (0, 255, 200), 2)
    cv2.line(frame, (w-1, 0), (w-1-cl, 0), (0, 255, 200), 2)
    cv2.line(frame, (w-1, 0), (w-1, cl), (0, 255, 200), 2)
    cv2.line(frame, (0, h-1), (cl, h-1), (0, 255, 200), 2)
    cv2.line(frame, (0, h-1), (0, h-1-cl), (0, 255, 200), 2)
    cv2.line(frame, (w-1, h-1), (w-1-cl, h-1), (0, 255, 200), 2)
    cv2.line(frame, (w-1, h-1), (w-1, h-1-cl), (0, 255, 200), 2)

    return frame
