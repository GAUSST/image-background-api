import cv2
import numpy as np
import onnxruntime as ort

class ESRGANUpscaler:
    def __init__(self, model_path="esrgan_x4.onnx"):
        self.ort_session = ort.InferenceSession(
            model_path, 
            providers=["CPUExecutionProvider"]
        )

    def upscale(self, image_array):
        # Validate input
        if not isinstance(image_array, np.ndarray):
            raise ValueError("Input must be a numpy array")
        if image_array.dtype != np.uint8:
            raise ValueError("Input array must be uint8 type")

        # Preprocess
        img = image_array.astype(np.float32) / 255.0
        img = np.transpose(img[:, :, [2, 1, 0]], (2, 0, 1))  # BGR to RGB and CHW
        img = np.expand_dims(img, axis=0)

        # Inference
        ort_inputs = {self.ort_session.get_inputs()[0].name: img}
        ort_outs = self.ort_session.run(None, ort_inputs)
        
        # Postprocess
        output = ort_outs[0].squeeze()
        output = np.transpose(output, (1, 2, 0))  # CHW to HWC
        output = output[:, :, [2, 1, 0]]  # RGB to BGR
        return (output.clip(0, 1) * 255).astype(np.uint8)
