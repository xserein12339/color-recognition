"""
只剔除【明确坏图】+ 【确凿标注错误】，剔除率 < 5%。
放行一切"HSV 与标签不一致但可能合理"的样本。
"""
import os
import numpy as np
from PIL import Image
import shutil

CLASSES = ["black", "blue", "brown", "green", "grey",
           "orange", "red", "violet", "white", "yellow"]


def rgb_to_hsv_median(arr):
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mx = arr.max(axis=2); mn = arr.min(axis=2); df = mx - mn
    h = np.zeros_like(mx)
    m = (df > 1e-8) & (mx == r); h[m] = (60 * ((g[m] - b[m]) / df[m]) + 360) % 360
    m = (df > 1e-8) & (mx == g); h[m] = 60 * ((b[m] - r[m]) / df[m]) + 120
    m = (df > 1e-8) & (mx == b); h[m] = 60 * ((r[m] - g[m]) / df[m]) + 240
    s = np.where(mx > 1e-8, df / mx, 0)
    return np.median(h), np.median(s), np.median(mx)


def should_drop(path, label):
    """返回 (是否剔除, 原因)。保守策略：只剔除"明显"错误"""
    try:
        im = Image.open(path).convert("RGB")
    except Exception as e:
        return True, f"read error: {e}"
    arr = np.asarray(im).astype(float) / 255.0
    h_, w_, _ = arr.shape
    if h_ < 8 or w_ < 8:
        return True, "too small"
    cc = arr[h_ // 4:3 * h_ // 4, w_ // 4:3 * w_ // 4]
    if cc.size == 0:
        return True, "empty center"
    H, S, V = rgb_to_hsv_median(cc)

    # ---- 确凿矛盾（用"绝对"阈值，不是"相对"阈值）----
    if label == "black" and V > 0.50:      return True, f"labeled black but V={V:.2f}"
    if label == "white" and V < 0.25:      return True, f"labeled white but V={V:.2f}"
    if label == "white" and S > 0.40:      return True, f"labeled white but S={S:.2f}"
    if label == "grey"  and S > 0.40:      return True, f"labeled grey but S={S:.2f}"
    if label == "grey"  and V > 0.97:      return True, f"labeled grey but V={V:.2f}"
    if label == "grey"  and V < 0.10:      return True, f"labeled grey but V={V:.2f}"
    if label == "red"   and 80 < H < 280:  return True, f"labeled red but H={H:.0f}"
    if label == "brown" and V > 0.92:      return True, f"labeled brown but V={V:.2f}"
    if label == "yellow" and S < 0.15:     return True, f"labeled yellow but S={S:.2f}"
    if label == "yellow" and V < 0.30:     return True, f"labeled yellow but V={V:.2f}"
    if label == "violet" and H < 200:      return True, f"labeled violet but H={H:.0f}"
    if label == "orange" and S < 0.20:     return True, f"labeled orange but S={S:.2f}"
    return False, ""


def clean_split(src, dst, report_path):
    kept, dropped = {c: 0 for c in CLASSES}, []
    for c in CLASSES:
        srcd = os.path.join(src, c)
        dstd = os.path.join(dst, c)
        os.makedirs(dstd, exist_ok=True)
        for fname in sorted(os.listdir(srcd)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            path = os.path.join(srcd, fname)
            drop, reason = should_drop(path, c)
            if drop:
                dropped.append((path, c, reason))
            else:
                shutil.copy2(path, os.path.join(dstd, fname))
                kept[c] += 1
    with open(report_path, "w") as f:
        f.write(f"{src}\n保留: {sum(kept.values())}\n剔除: {len(dropped)}\n\n")
        for c in CLASSES:
            f.write(f"  {c:7s}: {kept[c]}\n")
        f.write("\n被剔除:\n")
        for p, c, r in dropped:
            f.write(f"  {c:7s} {os.path.basename(p):25s} {r}\n")
    print(f"{src}: 保留 {sum(kept.values())}, 剔除 {len(dropped)}")


if __name__ == "__main__":
    clean_split("../data/calibration_data", "../data/calibration_clean", "../data/calibration_clean_report.txt")
    # clean_split("../data/val",   "../data/val_clean",   "../data/val_clean_report.txt")