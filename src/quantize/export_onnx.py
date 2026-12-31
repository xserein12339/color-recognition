# src/quantize/export_onnx.py
import os, sys, torch
QUANTIZE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(QUANTIZE_DIR)
sys.path.insert(0, os.path.join(SRC_DIR, "trainers"))
from train import ColorNet, CLASSES

ckpt = torch.load(os.path.join(SRC_DIR, "checkpoints", "best_colornet.pth"),
                  map_location="cpu")
use_sat = bool(ckpt.get("use_sat", False))
model = ColorNet(use_sat=use_sat).eval()
model.load_state_dict(ckpt["model"])

dummy = torch.randn(1, 3, 96, 96)
out_path = os.path.join(QUANTIZE_DIR, "colornet_fp32.onnx")

torch.onnx.export(
    model, dummy, out_path,
    export_params=True,
    opset_version=13,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes=None,          # 必须 None，CubeAI 要固定 shape
)

# 简化（可选，但建议做——CubeAI 的优化器对简化后的图更友好）
try:
    import onnx
    from onnxsim import simplify
    m = onnx.load(out_path)
    m_simp, ok = simplify(m)
    if ok:
        onnx.save(m_simp, out_path)
        print("[simplify] OK")
except Exception as e:
    print(f"[simplify] skipped: {e}")

print(f"[export] {out_path}")
