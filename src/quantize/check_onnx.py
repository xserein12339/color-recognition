"""
check_onnx.py —— ONNX Runtime 精度验证
完全自包含，不依赖 train.py
"""
import os
import argparse
import numpy as np
import onnxruntime as ort
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

val_tf = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

CLASSES = ["black", "blue", "brown", "green", "grey",
           "orange", "red", "violet", "white", "yellow"]

QUANTIZE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR      = os.path.dirname(QUANTIZE_DIR)
DEFAULT_VAL  = os.path.join(SRC_DIR, "data", "val")


def cm_to_report(cm):
    tp   = np.diag(cm).astype(float)
    pred = cm.sum(0).astype(float)
    true = cm.sum(1).astype(float)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec  = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f1   = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp),
                     where=(prec + rec) > 0)
    return prec, rec, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_path")
    ap.add_argument("--data", default=DEFAULT_VAL)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    sess = ort.InferenceSession(args.onnx_path,
                                providers=["CPUExecutionProvider"])
    in_meta  = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]
    in_name  = in_meta.name
    out_name = out_meta.name
    print(f"[onnx] {args.onnx_path}")
    print(f"       input={in_name} {in_meta.shape}")
    print(f"       output={out_name} {out_meta.shape}")

    batch_dim = in_meta.shape[0]
    fixed_batch = isinstance(batch_dim, int) and batch_dim > 0
    if fixed_batch:
        print(f"[info] 模型 batch 固定为 {batch_dim}")

    ds = datasets.ImageFolder(args.data, transform=val_tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0)
    print(f"[data] {args.data}  n={len(ds)}")

    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    correct, total = 0, 0
    for x, y in loader:
        if fixed_batch and batch_dim == 1:
            for i in range(x.size(0)):
                logits = sess.run([out_name],
                                  {in_name: x[i:i+1].numpy()})[0]
                pred = int(logits.argmax(1)[0])
                t = int(y[i])
                cm[t, pred] += 1
                correct += int(pred == t)
                total += 1
        else:
            logits = sess.run([out_name], {in_name: x.numpy()})[0]
            preds = logits.argmax(1)
            for t, p in zip(y.tolist(), preds.tolist()):
                cm[t, p] += 1
                correct += int(p == t)
                total += 1

    acc = correct / total
    print(f"\n[result] acc = {acc:.4f}  ({correct}/{total})")
    _, rec, _ = cm_to_report(cm)
    for i, c in enumerate(CLASSES):
        print(f"  {c:8s} rec={rec[i]:.3f}")


if __name__ == "__main__":
    main()