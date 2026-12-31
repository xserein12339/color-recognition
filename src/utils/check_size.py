"""
扫描并清理：将所有非 96×96 的图片剔除。

用法:
    python check_size.py            # 只扫描，输出尺寸分布 + 每类统计
    python check_size.py --move     # 扫描 + 把非 96×96 移到 ../data_quarantine/
    python check_size.py --delete   # 扫描 + 直接删除（更激进，不可恢复）

建议:
    1. 先跑 `python check_size.py` 看统计
    2. 确认尺寸分布合理后，再 `--move`（保留隔离区，可回滚）
    3. 只在确认无误后才考虑 `--delete`
"""
import os
import sys
import shutil
from collections import Counter
from PIL import Image

DATA_ROOT     = "../data"           # 原始数据根目录，含 train/ 和 val/
SPLITS        = ["train_clean", "val_clean"]
TARGET_SIZE   = (96, 96)            # PIL 返回 (W, H)
QUARANTINE    = "../data_quarantine"
LIST_PATH     = "../data_quarantine_list.txt"

CLASSES = ["black", "blue", "brown", "green", "grey",
           "orange", "red", "violet", "white", "yellow"]

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def scan(do_move=False, do_delete=False):
    size_counter = Counter()
    per_class_ok  = {c: 0 for c in CLASSES}
    per_class_bad = {c: 0 for c in CLASSES}
    bad_files = []      # (path, "split/class", size)

    for split in SPLITS:
        for c in CLASSES:
            d = os.path.join(DATA_ROOT, split, c)
            if not os.path.isdir(d):
                continue
            for fname in sorted(os.listdir(d)):
                if not fname.lower().endswith(EXTS):
                    continue
                path = os.path.join(d, fname)
                try:
                    with Image.open(path) as im:
                        size = im.size               # (W, H)
                        size = (int(size[0]), int(size[1]))
                except Exception as e:
                    size = ("ERROR", type(e).__name__)
                size_counter[size] += 1
                if size == TARGET_SIZE:
                    per_class_ok[c] += 1
                else:
                    per_class_bad[c] += 1
                    bad_files.append((path, f"{split}/{c}", size))

    # ---------- 报告 ----------
    print("=" * 78)
    print(f"图片尺寸分布 (target = {TARGET_SIZE})")
    print("=" * 78)
    for size, cnt in size_counter.most_common(30):
        mark = "  ✅" if size == TARGET_SIZE else "  ❌"
        print(f"  {str(size):30s} {cnt:6d}{mark}")
    if len(size_counter) > 30:
        print(f"  ... 还有 {len(size_counter) - 30} 种其他尺寸")

    total   = sum(size_counter.values())
    n_ok    = size_counter.get(TARGET_SIZE, 0)
    n_bad   = total - n_ok
    print(f"\n总图: {total}")
    print(f"✅ 96×96: {n_ok} ({n_ok/total*100:.1f}%)")
    print(f"❌ 其他:  {n_bad} ({n_bad/total*100:.1f}%)")

    print("\n每类统计 (ok / bad):")
    print(f"{'class':8s} {'ok':>6s} {'bad':>6s}")
    print("-" * 22)
    for c in CLASSES:
        print(f"{c:8s} {per_class_ok[c]:6d} {per_class_bad[c]:6d}")

    # 也按 split 汇总
    split_stats = {}
    for _, label, _ in bad_files:
        sp = label.split("/")[0]
        split_stats.setdefault(sp, 0)
        split_stats[sp] += 1
    if split_stats:
        print("\n每 split 被剔除数:")
        for sp, cnt in split_stats.items():
            print(f"  {sp:7s}: {cnt}")

    # ---------- 执行动作 ----------
    if not (do_move or do_delete):
        print("\n[提示] 未执行任何删除/移动。确认报告合理后，用:")
        print("        python check_size.py --move     # 移到隔离区（可回滚）")
        print("        python check_size.py --delete   # 直接删除（不可恢复）")
        return

    # 写清单（保命）
    os.makedirs(os.path.dirname(LIST_PATH), exist_ok=True)
    with open(LIST_PATH, "w") as f:
        f.write(f"# 非 {TARGET_SIZE} 的图片清单\n")
        for path, label, size in bad_files:
            f.write(f"{label}\t{size}\t{path}\n")
    print(f"\n[清单] {LIST_PATH}  ({len(bad_files)} 条)")

    if do_move:
        moved = 0
        for path, label, size in bad_files:
            # 目标: ../data_quarantine/train/black/xxx.png
            dst = os.path.join(QUARANTINE, label, os.path.basename(path))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            # 同名冲突时加序号
            if os.path.exists(dst):
                base, ext = os.path.splitext(os.path.basename(path))
                i = 1
                while os.path.exists(dst):
                    dst = os.path.join(QUARANTINE, label, f"{base}__{i}{ext}")
                    i += 1
            try:
                shutil.move(path, dst)
                moved += 1
            except Exception as e:
                print(f"[warn] move failed: {path} → {e}")
        print(f"[已完成] 移动 {moved} 张到 {QUARANTINE}/")

    elif do_delete:
        deleted = 0
        for path, _, _ in bad_files:
            try:
                os.remove(path)
                deleted += 1
            except Exception as e:
                print(f"[warn] delete failed: {path} → {e}")
        print(f"[已完成] 删除 {deleted} 张")


if __name__ == "__main__":
    do_move   = "--move"   in sys.argv
    do_delete = "--delete" in sys.argv
    if do_move and do_delete:
        print("不能同时 --move 和 --delete")
        sys.exit(1)
    scan(do_move, do_delete)