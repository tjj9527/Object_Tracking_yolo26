"""
YOLO检测器
"""
import cv2
import numpy as np
from typing import List, Tuple
from dataclasses import dataclass


@dataclass
class Detection:
    """检测结果数据类"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)


class YOLODetector:
    """YOLO检测器"""

    def __init__(self, trt_engine, class_names: List[str], conf_threshold: float = 0.5):
        """
        初始化检测器

        Args:
            trt_engine: TensorRT推理引擎
            class_names: 类别名称列表
            conf_threshold: 置信度阈值
        """
        self.engine = trt_engine
        self.class_names = class_names
        self.conf_threshold = conf_threshold

    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        执行目标检测

        Args:
            image: 输入图像

        Returns:
            检测结果列表
        """
        # 执行推理
        outputs = self.engine.infer(image)

        # 后处理（假设输出为[N, 85] 格式：x, y, w, h, conf, class_scores...）
        detections = self._postprocess(outputs, image.shape)

        return detections

    def _postprocess(self, outputs: dict, image_shape: Tuple[int, int, int]) -> List[Detection]:
        """
        后处理推理结果

        Args:
            outputs: 模型输出
            image_shape: 原始图像形状

        Returns:
            检测结果列表
        """
        detections = []

        # 这里需要根据实际的YOLO模型输出格式进行调整
        # 示例假设输出为 [1, num_detections, 85]
        predictions = outputs['output']  # 根据实际模型调整键名

        h, w = image_shape[:2]

        for pred in predictions[0]:
            x, y, box_w, box_h = pred[:4]
            conf = pred[4]

            # 过滤置信度
            if conf < self.conf_threshold:
                continue

            # 获取类别
            class_scores = pred[5:]
            class_id = np.argmax(class_scores)
            class_conf = class_scores[class_id]

            # 转换坐标（中心坐标 -> 左上右下坐标）
            x1 = max(0, int((x - box_w / 2) * w))
            y1 = max(0, int((y - box_h / 2) * h))
            x2 = min(w, int((x + box_w / 2) * w))
            y2 = min(h, int((y + box_h / 2) * h))

            detection = Detection(
                class_id=int(class_id),
                class_name=self.class_names[class_id],
                confidence=float(class_conf),
                bbox=(x1, y1, x2, y2)
            )
            detections.append(detection)

        return detections

    def set_confidence_threshold(self, threshold: float):
        """设置置信度阈值"""
        self.conf_threshold = threshold