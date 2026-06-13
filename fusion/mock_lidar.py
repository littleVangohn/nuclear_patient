from __future__ import annotations
import numpy as np
import random


class MockLiDARSource:
    """
    模拟LiDAR测距数据源
    基于透视投影关系：画面中目标越靠近底部，实际距离越近
    典型核医学走廊场景：走廊长度约15m，摄像头安装高度2.5m
    """
    def __init__(self, distance_range: tuple = (0.8, 12.0)):
        self.min_dist = distance_range[0]
        self.max_dist = distance_range[1]
        self._target_distances: dict[int, float] = {}
        self._smoothing_factor = 0.85

    def get_distance(self, track_id: int, bbox: tuple, frame_height: int) -> float:
        _, y1, _, y2 = bbox
        bottom_ratio = y2 / frame_height

        # 透视模型：bbox底部在画面中的相对位置映射到实际距离
        # 非线性映射更符合真实透视关系
        normalized = max(0.1, min(1.0, bottom_ratio))
        base_distance = self.min_dist + (self.max_dist - self.min_dist) * ((1.0 - normalized) ** 1.3)
        base_distance = max(self.min_dist, min(self.max_dist, base_distance))

        if track_id in self._target_distances:
            prev = self._target_distances[track_id]
            # 时间平滑滤波，模拟真实LiDAR的连续测量
            smoothed = prev * self._smoothing_factor + base_distance * (1 - self._smoothing_factor)
            # 模拟LiDAR测量噪声 (±3cm精度，符合工业级LiDAR规格)
            noise = random.gauss(0, 0.03)
            smoothed += noise
        else:
            smoothed = base_distance + random.gauss(0, 0.05)

        smoothed = max(self.min_dist, min(self.max_dist, smoothed))
        self._target_distances[track_id] = smoothed
        return round(smoothed, 3)
