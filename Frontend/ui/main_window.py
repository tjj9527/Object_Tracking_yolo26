"""
PyQt5主窗口
"""
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QHBoxLayout,
                             QVBoxLayout, QWidget, QLabel, QPushButton,
                             QComboBox, QSpinBox, QDoubleSpinBox, QListWidget,
                             QListWidgetItem, QLineEdit)
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from typing import List, Dict
import json


class ProcessingThread(QThread):
    """处理线程"""
    frame_processed = pyqtSignal(np.ndarray)
    tracking_data = pyqtSignal(list)

    def __init__(self, video_processor, detector, tracker):
        super().__init__()
        self.video_processor = video_processor
        self.detector = detector
        self.tracker = tracker
        self.is_running = False

    def run(self):
        """处理视频"""
        self.is_running = True
        while self.is_running:
            frame_data = self.video_processor.get_frame()
            if frame_data is None:
                continue

            frame, frame_count = frame_data

            # 检测
            detections = self.detector.detect(frame)

            # 跟踪
            tracks = self.tracker.update(detections)

            # 绘制结果
            display_frame = self._draw_results(frame, tracks)

            # 发送信号
            self.frame_processed.emit(display_frame)
            self.tracking_data.emit(tracks)

    def _draw_results(self, frame: np.ndarray, tracks: List) -> np.ndarray:
        """绘制跟踪结果"""
        display = frame.copy()

        for track in tracks:
            x1, y1, x2, y2 = track.bbox

            # 绘制框
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # 绘制标签
            label = f"ID:{track.track_id} {track.class_name} {track.confidence:.2f}"
            cv2.putText(display, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return display

    def stop(self):
        """停止处理"""
        self.is_running = False


class MainWindow(QMainWindow):
    """主窗口"""

    def __init__(self, config_file: str = 'config.json'):
        super().__init__()
        self.config_file = config_file
        self.config = self._load_config()

        # 初始化组件（这里应该在实际应用中初始化）
        self.detector = None
        self.tracker = None
        self.video_processor = None
        self.processing_thread = None

        self.init_ui()
        self.setWindowTitle('YOLO实时目标跟踪系统')
        self.resize(1600, 900)

    def init_ui(self):
        """初始化UI"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)

        # 左侧面板（1/6）
        left_panel = self._create_left_panel()
        main_layout.addLayout(left_panel, 1)

        # 中间面板（2/3）
        self.video_label = QLabel()
        self.video_label.setStyleSheet("background-color: black;")
        self.video_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.video_label, 4)

        # 右侧面板（1/6）
        right_panel = self._create_right_panel()
        main_layout.addLayout(right_panel, 1)

    def _create_left_panel(self) -> QVBoxLayout:
        """创建左侧输入面板"""
        layout = QVBoxLayout()

        layout.addWidget(QLabel("视频源配置", font=QFont('Arial', 12, QFont.Bold)))

        # 视频源列表
        self.video_source_list = QListWidget()
        layout.addWidget(self.video_source_list)

        # 添加视频源
        add_layout = QVBoxLayout()
        self.source_input = QLineEdit()
        self.source_input.setPlaceholderText("输入视频文件路径或摄像头ID(0,1...)")
        add_layout.addWidget(self.source_input)

        add_btn = QPushButton("添加视频源")
        add_btn.clicked.connect(self.add_video_source)
        add_layout.addWidget(add_btn)

        layout.addLayout(add_layout)

        # 控制按钮
        self.start_btn = QPushButton("开始处理")
        self.start_btn.clicked.connect(self.start_processing)
        layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("停止处理")
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)
        layout.addWidget(self.stop_btn)

        layout.addStretch()
        return layout

    def _create_right_panel(self) -> QVBoxLayout:
        """创建右侧参数配置面板"""
        layout = QVBoxLayout()

        layout.addWidget(QLabel("参数配置", font=QFont('Arial', 12, QFont.Bold)))

        # 置信度阈值
        layout.addWidget(QLabel("置信度阈值:"))
        self.conf_spinbox = QDoubleSpinBox()
        self.conf_spinbox.setRange(0.0, 1.0)
        self.conf_spinbox.setValue(0.5)
        self.conf_spinbox.setSingleStep(0.05)
        self.conf_spinbox.valueChanged.connect(self.update_confidence)
        layout.addWidget(self.conf_spinbox)

        # 跟踪目标类别
        layout.addWidget(QLabel("跟踪类别:"))
        self.class_combo = QComboBox()
        self.class_combo.addItems(['所有', '人', '车', '摩托车', '自行车'])
        layout.addWidget(self.class_combo)

        # 最大轨迹年龄
        layout.addWidget(QLabel("最大轨迹年龄:"))
        self.max_age_spinbox = QSpinBox()
        self.max_age_spinbox.setRange(1, 100)
        self.max_age_spinbox.setValue(30)
        layout.addWidget(self.max_age_spinbox)

        # 显示信息面板
        layout.addWidget(QLabel("实时信息", font=QFont('Arial', 12, QFont.Bold)))
        self.info_label = QLabel("就绪")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        layout.addStretch()
        return layout

    def add_video_source(self):
        """添加视频源"""
        source = self.source_input.text().strip()
        if source:
            item = QListWidgetItem(source)
            self.video_source_list.addItem(item)
            self.source_input.clear()
            self._save_config()

    def start_processing(self):
        """开始处理"""
        if self.video_source_list.count() == 0:
            self.info_label.setText("请先添加视频源")
            return

        # 获取选中的视频源
        selected_item = self.video_source_list.currentItem()
        if not selected_item:
            self.info_label.setText("请选择视频源")
            return

        source = selected_item.text()

        # 启动视频处理
        if self.video_processor:
            self.video_processor.stop()

        self.video_processor = VideoProcessor(source)
        self.video_processor.start_streaming()

        # 启动处理线程
        self.processing_thread = ProcessingThread(
            self.video_processor, self.detector, self.tracker
        )
        self.processing_thread.frame_processed.connect(self.display_frame)
        self.processing_thread.tracking_data.connect(self.update_tracking_info)
        self.processing_thread.start()

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.info_label.setText(f"处理中: {source}")

    def stop_processing(self):
        """停止处理"""
        if self.processing_thread:
            self.processing_thread.stop()
            self.processing_thread.wait()

        if self.video_processor:
            self.video_processor.stop()

        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.info_label.setText("已停止")

    def display_frame(self, frame: np.ndarray):
        """显示视频帧"""
        # 转换BGR到RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 缩放到标签尺寸
        h, w = rgb_frame.shape[:2]
        label_w = self.video_label.width()
        label_h = self.video_label.height()

        # 保持宽高比
        scale = min(label_w / w, label_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        rgb_frame = cv2.resize(rgb_frame, (new_w, new_h))

        # 转换为QPixmap
        q_image = QImage(rgb_frame.data, new_w, new_h,
                         3 * new_w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)

        self.video_label.setPixmap(pixmap)

    def update_tracking_info(self, tracks: List):
        """更新跟踪信息"""
        info_text = f"活跃轨迹数: {len(tracks)}\n"
        for track in tracks[:5]:  # 只显示前5个
            info_text += f"ID:{track.track_id} {track.class_name} {track.confidence:.2f}\n"

        self.info_label.setText(info_text)

    def update_confidence(self, value: float):
        """更新置信度阈值"""
        if self.detector:
            self.detector.set_confidence_threshold(value)

    def _load_config(self) -> dict:
        """加载配置文件"""
        try:
            with open(self.config_file, 'r') as f:
                return json.load(f)
        except:
            return {}

    def _save_config(self):
        """保存配置文件"""
        sources = [
            self.video_source_list.item(i).text()
            for i in range(self.video_source_list.count())
        ]
        self.config['sources'] = sources

        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.config, f, indent=2)
        except:
            pass

    def closeEvent(self, event):
        """关闭窗口"""
        self.stop_processing()
        super().closeEvent(event)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())