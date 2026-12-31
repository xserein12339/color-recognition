"""
evaluate_test.py —— 用已训练的 ColorNet 在 test 集上评估
位置: src/tests/evaluate_test.py

用法（从任意 cwd 运行都可以）:
    python evaluate_test.py
    python evaluate_test.py --ckpt ../../trainers/checkpoints/archive/best_after_clean.pth --tag clean_9014
    python evaluate_test.py --data-root ../../data/test --tag test_clean
    python evaluate_test.py --no-save-images    # 只算指标不落盘图
"""
import os
import sys
import json
import shutil
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

import matplotlib
matplotlib.use("Agg")            # 无头环境画图用
import matplotlib.pyplot as plt

# ---------- 定位 src/ 和 trainers/，让 `import train` 可用 ----------
THIS_FILE    = os.path.abspath(__file__)
TESTS_DIR    = os.path.dirname(THIS_FILE)
SRC_DIR      = os.path.dirname(TESTS_DIR)                 # .../src
TRAINERS_DIR = os.path.join(SRC_DIR, "trainers")
if TRAINERS_DIR not in sys.path:
    sys.path.insert(0, TRAINERS_DIR)

from train import ColorNet, CLASSES, val_tf, NUM_CLASSES, cm_to_report

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CKPT_CANDIDATES = [
    os.path.join(SRC_DIR,      "checkpoints", "best_colornet.pth"),
    os.path.join(TRAINERS_DIR, "checkpoints", "best_colornet.pth"),
]
DEFAULT_CKPT     = next((p for p in CKPT_CANDIDATES if os.path.isfile(p)), CKPT_CANDIDATES[0])
DEFAULT_TEST_DIR = os.path.join(SRC_DIR, "data", "test")
DEFAULT_SAVE_DIR = os.path.join(TESTS_DIR, "test_results")


class RemappedImageFolder(datasets.ImageFolder):
    """若 test 类别顺序与训练 CLASSES 不一致，重映射到训练顺序"""
    def __init__(self, root, mapping, **kwargs):
        super().__init__(root, **kwargs)
        self.mapping = mapping

    def __getitem__(self, i):
        x, y = super().__getitem__(i)
        return x, self.mapping[y]


def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=device)
    use_sat = bool(ckpt.get("use_sat", False))
    model = ColorNet(use_sat=use_sat).to(device).eval()
    model.load_state_dict(ckpt["model"])
    info = {
        "epoch": ckpt.get("epoch", -1),
        "val_acc": ckpt.get("val_acc", None),
        "use_sat": use_sat,
        "focal_gamma": ckpt.get("focal_gamma", 0),
    }
    print(f"[ckpt] {ckpt_path}")
    if info["val_acc"] is not None:
        print(f"       epoch={info['epoch']}  val_acc={info['val_acc']:.4f}  "
              f"use_sat={info['use_sat']}  focal_gamma={info['focal_gamma']}")
    return model, info


@torch.no_grad()
def evaluate_with_conf(model, loader, classes):
    n = len(classes)
    cm = np.zeros((n, n), dtype=int)
    records = []
    total_loss, correct, total = 0.0, 0, 0
    criterion = nn.CrossEntropyLoss()

    ds = loader.dataset
    paths = [ds.imgs[i][0] for i in range(len(ds))]

    idx = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * x.size(0)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(1)
        confs = probs.gather(1, preds.unsqueeze(1)).squeeze(1)
        correct += (preds == y).sum().item()
        total += x.size(0)
        for j in range(x.size(0)):
            yj, pj = int(y[j]), int(preds[j])
            cm[yj, pj] += 1
            records.append({
                "path": paths[idx],
                "true": classes[yj],
                "pred": classes[pj],
                "conf": round(float(confs[j]), 4),
            })
            idx += 1
    return cm, total_loss / total, correct / total, records


# ============================================================
# 图像落盘工具
# ============================================================
def save_error_images(wrong, save_dir, tag, topk_per_pair=20):
    """
    按 (true → pred) 分组保存错分样本图像。
    输出: <save_dir>/<tag>/wrong_imgs/<true>_to_<pred>/<file>_conf<xxx>.png
    """
    base = os.path.join(save_dir, tag, "wrong_imgs")
    os.makedirs(base, exist_ok=True)

    groups = {}
    for r in wrong:
        key = f"{r['true']}_to_{r['pred']}"
        groups.setdefault(key, []).append(r)

    n_saved = 0
    for key, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        d = os.path.join(base, key)
        os.makedirs(d, exist_ok=True)
        # 每组按 conf 降序取 topk（最自信错分的最可疑）
        for r in sorted(items, key=lambda r: -r["conf"])[:topk_per_pair]:
            src = r["path"]
            ext = os.path.splitext(src)[1]
            fname = f"{os.path.splitext(os.path.basename(src))[0]}_conf{r['conf']:.3f}{ext}"
            dst = os.path.join(d, fname)
            try:
                shutil.copy2(src, dst)
                n_saved += 1
            except Exception as e:
                print(f"[warn] copy failed: {src} → {e}")

    print(f"[saved] {n_saved} 张错分样本 → {base}/")
    print(f"        分组: {len(groups)} 个 (true→pred) 子目录，每组最多保存 {topk_per_pair} 张")
    return base


def save_confusion_png(cm, classes, save_dir, tag):
    """保存混淆矩阵热力图 PNG"""
    n = len(classes)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=60, ha="right", fontsize=9)
    ax.set_yticklabels(classes, fontsize=9)
    ax.set_xlabel("Pred"); ax.set_ylabel("True")

    thresh = cm.max() * 0.6 if cm.max() > 0 else 1
    for i in range(n):
        for j in range(n):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title(f"Test Confusion Matrix ({tag})")
    fig.tight_layout()

    out_dir = os.path.join(save_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"[saved] {path}")
    return path


def save_per_class_montage(wrong, classes, save_dir, tag):
    """
    可选：为每一对 (true→pred) 画一个九宫格拼图（最多 9 张错分图），
    便于快速人工确认"这些图是不是真被标错了"。
    """
    from PIL import Image
    base = os.path.join(save_dir, tag, "wrong_imgs_montage")
    os.makedirs(base, exist_ok=True)

    groups = {}
    for r in wrong:
        key = f"{r['true']}_to_{r['pred']}"
        groups.setdefault(key, []).append(r)

    for key, items in groups.items():
        items = sorted(items, key=lambda r: -r["conf"])[:9]
        n = len(items)
        if n == 0:
            continue
        fig, axes = plt.subplots(3, 3, figsize=(6, 6))
        for k, ax in enumerate(axes.flat):
            ax.axis("off")
            if k < n:
                try:
                    img = Image.open(items[k]["path"]).convert("RGB")
                    ax.imshow(img)
                    ax.set_title(f"conf={items[k]['conf']:.2f}", fontsize=7)
                except Exception:
                    pass
        fig.suptitle(key, fontsize=10)
        fig.tight_layout()
        out = os.path.join(base, f"{key}.png")
        fig.savefig(out, dpi=100)
        plt.close(fig)
    print(f"[saved] montage 拼图 → {base}/")


# ============================================================
# 报告
# ============================================================
def print_report(cm, classes, records, save_dir, tag="",
                 do_save_images=True, do_montage=False):
    n = len(classes)
    prec, rec, f1 = cm_to_report(cm)
    total = int(cm.sum())
    correct = int(np.diag(cm).sum())
    acc = correct / total if total else 0.0

    print("\n" + "=" * 78)
    print(f"{tag} 混淆矩阵 (total={total}, overall_acc={acc:.4f})")
    print("=" * 78)

    print(f"\n{'class':8s} {'N':>5s} {'recall':>8s} {'prec':>8s} {'f1':>8s}  主要误分类去向")
    print("-" * 78)
    for i, c in enumerate(classes):
        row = cm[i]
        n_true = int(row.sum())
        wrong = sorted(
            [(classes[j], int(row[j])) for j in range(n) if j != i and row[j] > 0],
            key=lambda x: -x[1]
        )[:3]
        wrong_str = ", ".join(f"{nm}:{cnt}" for nm, cnt in wrong) or "-"
        print(f"{c:8s} {n_true:5d} {rec[i]:8.3f} {prec[i]:8.3f} {f1[i]:8.3f}  {wrong_str}")

    print("\n完整混淆矩阵 (行=真实, 列=预测):")
    header = "        " + "".join(f"{c[:7]:>8s}" for c in classes)
    print(header)
    print("-" * len(header))
    for i, c in enumerate(classes):
        row_str = f"{c:8s}" + "".join(f"{cm[i, j]:8d}" for j in range(n))
        print(row_str)

    wrong = [r for r in records if r["true"] != r["pred"]]
    print(f"\n[错分样本] 共 {len(wrong)} 张，按置信度从高到低前 15:")
    for r in sorted(wrong, key=lambda r: -r["conf"])[:15]:
        print(f"  {r['true']:7s} → {r['pred']:7s}  conf={r['conf']:.3f}  "
              f"{os.path.basename(r['path'])}")

    # ---------- 保存 json ----------
    os.makedirs(save_dir, exist_ok=True)
    out = {
        "tag": tag,
        "classes": list(classes),
        "cm": cm.tolist(),
        "overall_acc": acc,
        "per_class": {
            classes[i]: {
                "N": int(cm[i].sum()),
                "recall": float(rec[i]),
                "precision": float(prec[i]),
                "f1": float(f1[i]),
            }
            for i in range(n)
        },
        "wrong": sorted(wrong, key=lambda r: -r["conf"]),
    }
    fname = f"test_report_{tag.replace(' ', '_').lower() or 'default'}.json"
    path = os.path.join(save_dir, fname)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[saved] {path}")

    # ---------- 保存图像 ----------
    if do_save_images:
        save_confusion_png(cm, classes, save_dir, tag)
        save_error_images(wrong, save_dir, tag, topk_per_pair=20)
        if do_montage:
            save_per_class_montage(wrong, classes, save_dir, tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT,
                    help=f"checkpoint 路径，默认 {DEFAULT_CKPT}")
    ap.add_argument("--data-root", default=DEFAULT_TEST_DIR,
                    help=f"test 集根目录，默认 {DEFAULT_TEST_DIR}")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--save-dir", default=DEFAULT_SAVE_DIR)
    ap.add_argument("--tag", default="", help="报告标签，区分不同 test 集")
    ap.add_argument("--no-save-images", action="store_true",
                    help="不保存错分样本图片 / 混淆矩阵热力图")
    ap.add_argument("--montage", action="store_true",
                    help="额外生成 per-class 九宫格拼图（人工快速核查）")
    args = ap.parse_args()

    print(f"[cwd]  {os.getcwd()}")
    print(f"[src]  {SRC_DIR}")

    if not os.path.isfile(args.ckpt):
        print(f"[error] ckpt 不存在: {args.ckpt}")
        return
    if not os.path.isdir(args.data_root):
        print(f"[error] data_root 不存在: {args.data_root}")
        return

    model, _ = load_model(args.ckpt)

    test_ds = datasets.ImageFolder(args.data_root, transform=val_tf)
    print(f"[data] {args.data_root}")
    print(f"       classes: {test_ds.classes}")
    print(f"       n_samples: {len(test_ds)}")

    if test_ds.classes != CLASSES:
        print(f"[warn] ImageFolder classes != CLASSES，将按名字重映射到训练顺序")
        mapping = {i: CLASSES.index(c) for i, c in enumerate(test_ds.classes)}
        test_ds = RemappedImageFolder(args.data_root, mapping, transform=val_tf)

    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, pin_memory=True)
    cm, test_loss, test_acc, records = evaluate_with_conf(model, loader, CLASSES)

    print(f"\n[result] test_loss={test_loss:.4f}  test_acc={test_acc:.4f}")

    tag = args.tag or os.path.basename(args.data_root.rstrip("/")) or "default"
    print_report(cm, CLASSES, records, args.save_dir, tag=tag,
                 do_save_images=not args.no_save_images,
                 do_montage=args.montage)


if __name__ == "__main__":
    main()