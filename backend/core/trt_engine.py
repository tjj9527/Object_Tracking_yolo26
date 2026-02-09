"""
TensorRT模型加载与推理引擎
"""
import tensorrt as trt
import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit
from typing import List, Tuple


class TRTEngine:
    """TensorRT推理引擎"""

    def __init__(self, trt_model_path: str, input_size: Tuple[int, int] = (640, 640)):
        """
        初始化TensorRT引擎

        Args:
            trt_model_path: .trt模型文件路径
            input_size: 输入分辨率
        """
        self.input_size = input_size
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        # 加载TensorRT模型
        with open(trt_model_path, 'rb') as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        # 获取输入输出信息
        self.input_names = []
        self.output_names = []
        for i in range(self.engine.num_bindings):
            if self.engine.binding_is_input(i):
                self.input_names.append(self.engine.get_binding_name(i))
            else:
                self.output_names.append(self.engine.get_binding_name(i))

        self.bindings = [None] * self.engine.num_bindings
        self.outputs = {}

    def infer(self, image_np: np.ndarray) -> dict:
        """
        执行推理

        Args:
            image_np: 输入图像(numpy array, RGB格式, 形状为(H,W,3))

        Returns:
            推理结果字典
        """
        # 预处理：缩放和归一化
        image_resized = self._preprocess(image_np)

        # 创建GPU内存并复制数据
        input_data = np.ascontiguousarray(image_resized.flatten())
        self.bindings[0] = cuda.mem_alloc(input_data.nbytes)
        cuda.memcpy_htod_async(self.bindings[0], input_data, self.stream)

        # 分配输出内存
        for i, output_name in enumerate(self.output_names):
            output_shape = self.context.get_binding_shape(len(self.input_names) + i)
            output_size = np.prod(output_shape) * 4  # 假设为float32
            self.bindings[len(self.input_names) + i] = cuda.mem_alloc(output_size)

        # 执行推理
        self.context.execute_async_v2(self.bindings, self.stream)
        self.stream.synchronize()

        # 读取输出
        outputs = {}
        for i, output_name in enumerate(self.output_names):
            output_shape = self.context.get_binding_shape(len(self.input_names) + i)
            output_data = cuda.pagelocked_empty(tuple(output_shape), dtype=np.float32)
            cuda.memcpy_dtoh_async(output_data, self.bindings[len(self.input_names) + i], self.stream)
            self.stream.synchronize()
            outputs[output_name] = output_data

        return outputs

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        图像预处理

        Args:
            image: 输入图像

        Returns:
            处理后的图像
        """
        from cv2 import resize, cvtColor, COLOR_BGR2RGB

        # 缩放
        image = resize(image, self.input_size)

        # 归一化
        image = image.astype(np.float32) / 255.0

        # 转换格式 (H, W, C) -> (C, H, W)
        image = np.transpose(image, (2, 0, 1))

        # 添加batch维度
        image = np.expand_dims(image, axis=0)

        return image

    def __del__(self):
        """清理资源"""
        for binding in self.bindings:
            if binding:
                binding.free()