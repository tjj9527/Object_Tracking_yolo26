"""
视频处理流程
"""
import cv2
import numpy as np
from typing import Generator, Tuple, List, Optional
from threading import Thread, Event
from queue import Queue


class VideoProcessor:
    """视频处理器"""

    def __init__(self, source: str, fps: int = 30):
        """
        初始化视频处理器

        Args:
            source: 视频源（文件路径或摄像头索引）
            fps: 目标帧率
        """
        self.source = source
        self.fps = fps
        self.cap = None
        self.is_running = False
        self.frame_queue = Queue(maxsize=10)
        self.stop_event = Event()

    def open(self) -> bool:
        """打开视频源"""
        try:
            # 尝试打开作为整数（摄像头索引）
            if isinstance(self.source, str) and self.source.isdigit():
                self.cap = cv2.VideoCapture(int(self.source))
            else:
                self.cap = cv2.VideoCapture(self.source)

            return self.cap.isOpened()
        except Exception as e:
            print(f"打开视频源失败: {e}")
            return False

    def start_streaming(self):
        """启动视频流线程"""
        if not self.open():
            raise RuntimeError(f"无法打开视频源: {self.source}")

        self.is_running = True
        self.stop_event.clear()
        thread = Thread(target=self._read_frames, daemon=True)
        thread.start()

    def _read_frames(self):
        """读取视频帧（后台线程）"""
        frame_count = 0
        while self.is_running and not self.stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                break

            # 限制帧率
            frame_count += 1

            try:
                self.frame_queue.put_nowait((frame, frame_count))
            except:
                # 队列满，丢弃最旧的帧
                try:
                    self.frame_queue.get_nowait()
                    self.frame_queue.put_nowait((frame, frame_count))
                except:
                    pass

    def get_frame(self, timeout: float = 1.0) -> Optional[Tuple[np.ndarray, int]]:
        """
        获取下一帧

        Returns:
            (frame, frame_count) 或 None
        """
        try:
            return self.frame_queue.get(timeout=timeout)
        except:
            return None

    def stop(self):
        """停止视频流"""
        self.is_running = False
        self.stop_event.set()
        if self.cap:
            self.cap.release()

    def get_properties(self) -> dict:
        """获取视频属性"""
        if not self.cap:
            return {}

        return {
            'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': self.cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        }