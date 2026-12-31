"""
quantize_onnx_qdq.py —— 用 ONNX Runtime 做 QDQ 静态 INT8 量化
完全自包含，不依赖 train.py
"""
import os
import argparse
import numpy as np
from onnxruntime.quantization import (
    quantize_static, CalibrationDataReader,
    QuantFormat, QuantType,
)
from torchvision import datasets, transforms

# ---- val_tf 直接内联（与 train.py 保持一致）----
val_tf = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

QUANTIZE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_DIR    = os.path.join(QUANTIZE_DIR, "calib")
FP32_ONNX    = os.path.join(QUANTIZE_DIR, "colornet_fp32.onnx")
INT8_ONNX    = os.path.join(QUANTIZE_DIR, "colornet_int8_qdq.onnx")


class CalibReader(CalibrationDataReader):
    def __init__(self, calib_dir, input_name):
        ds = datasets.ImageFolder(calib_dir, transform=val_tf)
        self.input_name = input_name
        self.data = [ds[i][0].numpy()[None] for i in range(len(ds))]
        self.idx = 0
        print(f"[calib] {len(self.data)} samples from {calib_dir}")

    def get_next(self):
        if self.idx >= len(self.data):
            return None
        x = self.data[self.idx]
        self.idx += 1
        return {self.input_name: x}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  default=FP32_ONNX)
    ap.add_argument("--output", default=INT8_ONNX)
    ap.add_argument("--calib",  default=CALIB_DIR)
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--input-name", default="input")
    args = ap.parse_args()

    print(f"[input]  {args.input}")
    print(f"[output] {args.output}")
    print(f"[calib]  {args.calib}")
    print(f"[format] QDQ / QUInt8 / QInt8 / per-channel={args.per_channel}")

    reader = CalibReader(args.calib, args.input_name)
    quantize_static(
        model_input=args.input,
        model_output=args.output,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=args.per_channel,
    )
    print(f"\n[done] {args.output}")


if __name__ == "__main__":
    main()