"""
ColorNet 训练脚本 —— 带训练时实时可视化
- 实时 loss / accuracy 曲线
- 实时 grey / orange per-class recall 趋势（定位两个难类）
- 实时混淆矩阵热力图（观察 grey/orange 的质量漏到哪几列）
- 无显示环境(SSH/服务器)自动降级为静默训练，不报错
- 训练结束打印易读混淆矩阵 + 每类 recall/prec/f1 + 主要误分类去向
- 可选 Focal Loss（--focal-gamma）与饱和特征通道（--use-sat）

用法:
    python train.py                 # 正常训练(需真实数据)
    python train.py --synthetic     # 用随机数据自检可视化是否正常
    python train.py --no-live       # 关闭实时窗口(等价远程)
    python train.py --focal-gamma 1.5   # 启用 Focal Loss
    python train.py --use-sat       # 4 通道(加饱和特征)
"""
import os
import sys
import json
import time
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# ---------- Matplotlib backend 需在 import pyplot 之前设置 ----------
import matplotlib
try:
    matplotlib.use("TkAgg")
except Exception:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 1. 配置区
# ============================================================
DATA_ROOT    = "../data"
IMG_SIZE     = 96
BATCH_SIZE   = 64
EPOCHS       = 60
LR           = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS  = 4

CLASSES = ["black", "blue", "brown", "green", "grey",
           "orange", "red", "violet", "white", "yellow"]
NUM_CLASSES = len(CLASSES)
IDX_GREY   = CLASSES.index("grey")
IDX_ORANGE = CLASSES.index("orange")

SAVE_DIR = "./checkpoints"
PLOT_DIR = "./plots"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


# ============================================================
# 2. 数据增强 & DataLoader
# ============================================================
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.25, hue=0.05),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


class SyntheticColorDS(Dataset):
    def __init__(self, n=512):
        self.n = n
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        label = i % NUM_CLASSES
        base = torch.full((3, IMG_SIZE, IMG_SIZE), 0.2)
        base[label % 3] += 0.6
        x = base + torch.randn(3, IMG_SIZE, IMG_SIZE) * 0.4
        return x, label


def build_loaders(synthetic):
    if synthetic:
        tr, va = SyntheticColorDS(512), SyntheticColorDS(192)
    else:
        tr = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), transform=train_tf)
        va = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"),   transform=val_tf)
        print("训练集类别顺序:", tr.classes)
        assert tr.classes == CLASSES, (
            f"CLASSES={CLASSES}\n与目录类别 {tr.classes} 不一致，请修改 CLASSES 顺序。")
    return (DataLoader(tr, BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS,
                       pin_memory=True, drop_last=True),
            DataLoader(va, BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                       pin_memory=True))


# ============================================================
# 3. 损失函数：Focal Loss（可选）
# ============================================================
class FocalLoss(nn.Module):
    """
    Focal Loss：对'已分对且置信度高'的样本降权，让梯度集中在难例。
    gamma=1.5 温和聚焦；gamma=2.0 更激进。
    alpha: None 或 shape=(NUM_CLASSES,) 的 per-class 权重（可选，进一步强化难类）。
    """
    def __init__(self, gamma=1.5, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        log_pt = F.log_softmax(logits, dim=1)
        log_pt = log_pt.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1 - pt) ** self.gamma) * log_pt
        if self.alpha is not None:
            loss = self.alpha[targets] * loss
        return loss.mean()


# ============================================================
# 4. 模型：ColorNet
# ============================================================
class ColorNet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, use_sat=False):
        super().__init__()
        self.use_sat = use_sat
        in_ch = 4 if use_sat else 3

        def block(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                nn.Conv2d(co, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                nn.MaxPool2d(2), nn.Dropout2d(0.1))

        self.features = nn.Sequential(block(in_ch, 32), block(32, 64), block(64, 128))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, num_classes))

    def forward(self, x):
        if self.use_sat:
            # 用 max-min 近似饱和度；Normalize 后数值范围不影响判别
            sat = x.max(dim=1, keepdim=True)[0] - x.min(dim=1, keepdim=True)[0]
            x = torch.cat([x, sat], dim=1)
        return self.classifier(self.gap(self.features(x)))


# ============================================================
# 5. 实时可视化组件
# ============================================================
class LiveCurves:
    def __init__(self):
        self.fig, (self.ax1, self.ax2, self.ax3) = plt.subplots(
            1, 3, figsize=(16, 4.6))
        self.fig.canvas.manager.set_window_title("ColorNet Training (Live)")

        self.tr_loss, = self.ax1.plot([], [], "b-",  lw=1.8, label="train")
        self.va_loss, = self.ax1.plot([], [], "r--", lw=1.8, label="val")
        self.tr_acc,  = self.ax2.plot([], [], "b-",  lw=1.8, label="train")
        self.va_acc,  = self.ax2.plot([], [], "r--", lw=1.8, label="val")
        self.grey_rec, = self.ax3.plot([], [], "k-",  lw=2.5, label="grey recall")
        self.oran_rec, = self.ax3.plot([], [], color="darkorange", lw=2.5,
                                       label="orange recall")

        for ax, ttl, ylab in [(self.ax1, "Loss", "Loss"),
                              (self.ax2, "Accuracy", "Acc (0~1)"),
                              (self.ax3, "Hard-class Recall", "Recall")]:
            ax.set_title(ttl); ax.set_xlabel("Epoch"); ax.set_ylabel(ylab)
            ax.grid(True, ls="--", alpha=0.4); ax.legend(loc="lower right")
        for ax in (self.ax2, self.ax3):
            ax.set_ylim(0, 1.05)
        self.fig.tight_layout()

    def update(self, h):
        e = np.arange(1, len(h["train_loss"]) + 1)
        self.tr_loss.set_data(e, h["train_loss"])
        self.va_loss.set_data(e, h["val_loss"])
        self.tr_acc.set_data(e,  h["train_acc"])
        self.va_acc.set_data(e,  h["val_acc"])
        grey = [r[IDX_GREY]   for r in h["per_class_recall"]]
        oran = [r[IDX_ORANGE] for r in h["per_class_recall"]]
        self.grey_rec.set_data(e, grey)
        self.oran_rec.set_data(e, oran)
        xmax = max(10, len(e))
        for ax in (self.ax1, self.ax2, self.ax3):
            ax.relim(); ax.autoscale_view()
            ax.set_xlim(1, xmax)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        time.sleep(0.001)


class LiveConfusion:
    def __init__(self, classes):
        self.n = len(classes)
        self.fig, self.ax = plt.subplots(figsize=(7, 6))
        self.fig.canvas.manager.set_window_title("Confusion Matrix (Live, val set)")
        self.im = self.ax.imshow(np.zeros((self.n, self.n)), cmap="Blues", vmin=0)
        self.ax.set_xticks(range(self.n)); self.ax.set_yticks(range(self.n))
        self.ax.set_xticklabels(classes, rotation=60, ha="right", fontsize=8)
        self.ax.set_yticklabels(classes, fontsize=8)
        self.ax.set_xlabel("Pred"); self.ax.set_ylabel("True")
        self.txts = [[self.ax.text(j, i, "", ha="center", va="center", fontsize=7)
                      for j in range(self.n)] for i in range(self.n)]
        self.fig.tight_layout()

    def update(self, cm):
        self.im.set_data(cm)
        self.im.set_clim(0, max(cm.max(), 1))
        for i in range(self.n):
            for j in range(self.n):
                self.txts[i][j].set_text(str(cm[i, j]))
                self.txts[i][j].set_color("white" if cm[i, j] > cm.max() * 0.6 else "black")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        time.sleep(0.001)


def enable_live():
    if os.environ.get("NO_LIVE"):
        return False
    if matplotlib.get_backend().lower() == "agg":
        return False
    try:
        f, ax = plt.subplots(figsize=(2, 2))
        ax.plot([0, 1], [0, 1])
        plt.show(block=False)
        plt.pause(0.01)
        plt.close(f)
        return True
    except Exception as e:
        print(f"[warn] 实时窗口不可用({e})，自动切换为静默模式(Agg)。")
        plt.close("all")
        try:
            matplotlib.use("Agg")
        except Exception:
            pass
        return False


# ============================================================
# 6. 评估与报告
# ============================================================
def cm_to_report(cm):
    tp   = np.diag(cm).astype(float)
    pred = cm.sum(0).astype(float)
    true = cm.sum(1).astype(float)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec  = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f1   = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp),
                     where=(prec + rec) > 0)
    return prec, rec, f1


@torch.no_grad()
def evaluate(model, loader, num_classes=NUM_CLASSES):
    model.eval()
    criterion = nn.CrossEntropyLoss()   # val_loss 用 CE，保持与历史可比
    total_loss, correct, total = 0.0, 0, 0
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        total_loss += criterion(logits, y).item() * x.size(0)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        for t, p in zip(y.tolist(), pred.tolist()):
            cm[t, p] += 1
    _, rec, _ = cm_to_report(cm)
    return total_loss / total, correct / total, cm, rec


def print_confusion_report(cm, classes, topk=3):
    """打印易读的混淆矩阵：每类 recall/precision/f1 + 主要误分类去向 + 完整矩阵表。"""
    n = len(classes)
    prec, rec, f1 = cm_to_report(cm)
    total = int(cm.sum())
    correct = int(np.diag(cm).sum())

    print("\n" + "=" * 78)
    print(f"混淆矩阵 (val, total={total}, overall_acc={correct/total:.4f})")
    print("=" * 78)

    print(f"\n{'class':8s} {'N':>5s} {'recall':>8s} {'prec':>8s} {'f1':>8s}  主要误分类去向")
    print("-" * 78)
    for i, c in enumerate(classes):
        row = cm[i]
        n_true = int(row.sum())
        wrong = sorted(
            [(classes[j], int(row[j])) for j in range(n) if j != i and row[j] > 0],
            key=lambda x: -x[1]
        )[:topk]
        wrong_str = ", ".join(f"{name}:{cnt}" for name, cnt in wrong) or "-"
        print(f"{c:8s} {n_true:5d} {rec[i]:8.3f} {prec[i]:8.3f} {f1[i]:8.3f}  {wrong_str}")

    print("\n完整混淆矩阵 (行=真实, 列=预测):")
    header = "        " + "".join(f"{c[:7]:>8s}" for c in classes)
    print(header)
    print("-" * len(header))
    for i, c in enumerate(classes):
        row_str = f"{c:8s}" + "".join(f"{cm[i, j]:8d}" for j in range(n))
        print(row_str)

    print("\n难类明细:")
    for target in ("grey", "orange", "brown", "white", "yellow"):
        if target not in classes:
            continue
        i = classes.index(target)
        row = cm[i]
        n_true = int(row.sum())
        if n_true == 0:
            continue
        wrong = sorted(
            [(classes[j], int(row[j])) for j in range(n) if j != i and row[j] > 0],
            key=lambda x: -x[1]
        )
        wrong_str = ", ".join(f"{name}:{cnt}" for name, cnt in wrong) or "无"
        print(f"  {target:7s} recall={rec[i]:.3f} (N={n_true}) → 漏到: {wrong_str}")

    print("=" * 78 + "\n")


# ============================================================
# 7. 训练主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="随机数据自检可视化")
    ap.add_argument("--no-live", action="store_true", help="关闭实时窗口")
    ap.add_argument("--focal-gamma", type=float, default=0.0,
                    help="0=CE, >0 用 Focal Loss(gamma)")
    ap.add_argument("--use-sat", action="store_true",
                    help="ColorNet 增加饱和特征通道（4 通道输入）")
    args = ap.parse_args()

    live = enable_live() and (not args.no_live)

    train_loader, val_loader = build_loaders(args.synthetic)

    model = ColorNet(use_sat=args.use_sat).to(device)

    # --- 损失函数 ---
    if args.focal_gamma > 0:
        criterion = FocalLoss(gamma=args.focal_gamma).to(device)
        loss_name = f"FocalLoss(gamma={args.focal_gamma})"
    else:
        criterion = nn.CrossEntropyLoss()
        loss_name = "CrossEntropy"

    print(f"[info] 损失函数: {loss_name} | use_sat={args.use_sat} | device={device}")

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    curves = LiveCurves() if live else None
    conf   = LiveConfusion(CLASSES) if live else None
    if live:
        plt.show(block=False)

    history = {"train_loss": [], "train_acc": [], "val_loss": [],
               "val_acc": [], "per_class_recall": []}
    best_acc, t0 = 0.0, time.time()
    last_cm = None

    for epoch in range(EPOCHS):
        model.train()
        run_loss, run_correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            pred = logits.argmax(1)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * x.size(0)
            run_correct += (pred == y).sum().item()
            n += x.size(0)
        scheduler.step()
        train_loss, train_acc = run_loss / n, run_correct / n

        val_loss, val_acc, cm, rec = evaluate(model, val_loader)
        last_cm = cm

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["per_class_recall"].append(rec.tolist())

        print(f"[{epoch+1:02d}/{EPOCHS}] "
              f"loss {train_loss:.4f}->{val_loss:.4f} | "
              f"acc {train_acc:.3f}->{val_acc:.3f} | "
              f"grey_rec {rec[IDX_GREY]:.2f} orange_rec {rec[IDX_ORANGE]:.2f} | "
              f"lr {optimizer.param_groups[0]['lr']:.5f}")

        if live:
            curves.update(history)
            if (epoch + 1) % 3 == 0:
                conf.update(cm)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_acc": val_acc,
                "classes": CLASSES,
                "use_sat": args.use_sat,
                "focal_gamma": args.focal_gamma,
            }, os.path.join(SAVE_DIR, "best_colornet.pth"))

    dur = time.time() - t0
    print(f"\n完成 | best val_acc={best_acc:.4f} | 用时 {dur/60:.1f} min")

    # 先打印报告 + 保存，最后才 show（plt.show 会阻塞，顺序很重要）
    print_confusion_report(last_cm, CLASSES)

    save_static(history, last_cm)
    with open(os.path.join(SAVE_DIR, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(SAVE_DIR, "confusion.json"), "w") as f:
        json.dump({"classes": CLASSES, "cm": last_cm.tolist()}, f, indent=2)
    print(f"[saved] {SAVE_DIR}/best_colornet.pth | history.json | confusion.json")
    print(f"[saved] {PLOT_DIR}/training_curves.png | confusion.png")

    # 最后才阻塞等待用户关窗口
    if live:
        print("\n[窗口保持中] 关闭所有 matplotlib 窗口后程序退出...")
        plt.ioff()
        plt.show()


def save_static(history, cm):
    h = history
    e = np.arange(1, len(h["train_loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.plot(e, h["train_loss"], "b-", label="train")
    a1.plot(e, h["val_loss"], "r--", label="val")
    a1.set_title("Loss"); a1.set_xlabel("Epoch"); a1.legend(); a1.grid(alpha=0.4)
    a2.plot(e, h["train_acc"], "b-", label="train")
    a2.plot(e, h["val_acc"], "r--", label="val")
    a2.set_title("Accuracy"); a2.set_xlabel("Epoch"); a2.set_ylim(0, 1.05)
    a2.legend(); a2.grid(alpha=0.4)
    fig.tight_layout(); fig.savefig(os.path.join(PLOT_DIR, "training_curves.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASSES, rotation=60, ha="right")
    ax.set_yticklabels(CLASSES)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.6 else "black", fontsize=9)
    fig.colorbar(im); ax.set_title("Final Confusion Matrix (val)")
    fig.tight_layout(); fig.savefig(os.path.join(PLOT_DIR, "confusion.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()