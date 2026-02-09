"""
目标跟踪器（使用ByteTrack算法）
"""
import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class Track:
    """轨迹数据类"""
    track_id: int
    class_id: int
    class_name: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    age: int  # 轨迹年龄
    last_detection_frame: int


class ByteTracker:
    """ByteTrack目标跟踪器"""

    def __init__(self, max_age: int = 30, min_hits: int = 3):
        """
        初始化跟踪器

        Args:
            max_age: 轨迹最大生存帧数
            min_hits: 轨迹需要最少检测帧数才认为有效
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: Dict[int, Track] = {}
        self.next_id = 1
        self.frame_count = 0

    def update(self, detections: List) -> List[Track]:
        """
        更新跟踪器

        Args:
            detections: 检测结果列表

        Returns:
            活跃轨迹列表
        """
        self.frame_count += 1

        # 与现有轨迹进行匹配
        matched_tracks = self._match_detections(detections)

        # 更新现有轨迹
        for track_id, detection in matched_tracks.items():
            self.tracks[track_id].bbox = detection.bbox
            self.tracks[track_id].confidence = detection.confidence
            self.tracks[track_id].age += 1
            self.tracks[track_id].last_detection_frame = self.frame_count

        # 创建新轨迹
        matched_detection_indices = set(matched_tracks.values())
        for i, detection in enumerate(detections):
            if i not in matched_detection_indices:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = Track(
                    track_id=track_id,
                    class_id=detection.class_id,
                    class_name=detection.class_name,
                    bbox=detection.bbox,
                    confidence=detection.confidence,
                    age=1,
                    last_detection_frame=self.frame_count
                )

        # 移除过期轨迹
        expired_track_ids = [
            track_id for track_id, track in self.tracks.items()
            if self.frame_count - track.last_detection_frame > self.max_age
        ]
        for track_id in expired_track_ids:
            del self.tracks[track_id]

        # 返回有效轨迹（age >= min_hits）
        active_tracks = [
            track for track in self.tracks.values()
            if track.age >= self.min_hits
        ]

        return active_tracks

    def _match_detections(self, detections: List) -> Dict[int, int]:
        """
        使用IOU进行匹配

        Args:
            detections: 检测结果

        Returns:
            轨迹ID -> 检测索引的映射
        """
        matched = {}

        for track_id, track in list(self.tracks.items()):
            best_iou = 0
            best_det_idx = -1

            for det_idx, detection in enumerate(detections):
                # 检查类别是否匹配
                if track.class_id != detection.class_id:
                    continue

                iou = self._compute_iou(track.bbox, detection.bbox)
                if iou > best_iou and iou > 0.3:  # 0.3为IOU阈值
                    best_iou = iou
                    best_det_idx = det_idx

            if best_det_idx >= 0:
                matched[track_id] = best_det_idx

        return matched

    @staticmethod
    def _compute_iou(bbox1: Tuple, bbox2: Tuple) -> float:
        """计算两个bbox的IOU"""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2

        # 计算交集
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        inter_area = max(0, inter_x_max - inter_x_min) * max(0, inter_y_max - inter_y_min)

        # 计算并集
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area

        return inter_area / union_area if union_area > 0 else 0