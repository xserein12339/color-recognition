import os
import shutil
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

# ================= 配置区域 =================
INPUT_DIR = "../mydata/training_dataset_final"
OUTPUT_DIR = "../data"
CALIBRATION_DIR = "../data/calibration_data"
TARGET_CALIBRATION_SAMPLES = 150  # 目标校准样本总数 (建议 100-200 张)
RANDOM_SEED = 42  # 固定随机种子，保证结果可复现


# ===========================================

def split_and_copy():
    input_path = Path(INPUT_DIR)
    output_path = Path(OUTPUT_DIR)
    calib_path = Path(CALIBRATION_DIR)

    if not input_path.exists():
        print(f"错误: 找不到输入目录 {INPUT_DIR}")
        return

    # 创建输出目录结构
    for split in ['train', 'val', 'test']:
        (output_path / split).mkdir(parents=True, exist_ok=True)
    calib_path.mkdir(parents=True, exist_ok=True)

    # 统计类别总数
    class_dirs = [d for d in input_path.iterdir() if d.is_dir()]
    num_classes = len(class_dirs)
    if num_classes == 0:
        print("❌ 错误: 未找到任何类别目录")
        return

    # 动态计算每类校准样本数，确保总数接近目标值
    samples_per_class = max(1, TARGET_CALIBRATION_SAMPLES // num_classes)
    print(f"📊 检测到 {num_classes} 个类别，每类将抽取约 {samples_per_class} 张用于量化校准。\n")

    total_count = 0
    calibration_files = []

    for class_dir in class_dirs:
        class_name = class_dir.name

        # 兼容多种图片扩展名（大小写不敏感）
        image_files = []
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp']:
            image_files.extend([str(f) for f in class_dir.glob(ext)])
            image_files.extend([str(f) for f in class_dir.glob(ext.upper())])

        # 去重（防止某些文件系统大小写不敏感导致重复）
        image_files = list(set(image_files))

        if not image_files:
            print(f"⚠️ 警告: 类别 {class_name} 中没有找到图片文件")
            continue

        # 提取父目录名作为类别标签，用于 stratify
        labels = [Path(f).parent.name for f in image_files]

        # 1. 第一次划分：70% 训练集，30% 临时集
        train_files, temp_files = train_test_split(
            image_files, test_size=0.3, random_state=RANDOM_SEED, stratify=labels
        )

        # 2. 第二次划分：15% 验证集，15% 测试集
        temp_labels = [Path(f).parent.name for f in temp_files]
        val_files, test_files = train_test_split(
            temp_files, test_size=0.5, random_state=RANDOM_SEED, stratify=temp_labels
        )

        # 3. 【核心逻辑】从训练集中抽取校准样本
        # TFLite PTQ 的校准集不需要与训练集独立，关键是分布要具有代表性
        calib_sample_count = min(len(train_files), samples_per_class)
        calib_files = random.sample(train_files, calib_sample_count)
        calibration_files.extend(calib_files)

        # 4. 复制文件到对应目录
        def copy_files(file_list, dest_dir):
            dest_class_dir = dest_dir / class_name
            dest_class_dir.mkdir(parents=True, exist_ok=True)
            for f in file_list:
                shutil.copy(f, dest_class_dir / Path(f).name)

        copy_files(train_files, output_path / 'train')
        copy_files(val_files, output_path / 'val')
        copy_files(test_files, output_path / 'test')

        # 校准集平铺存放
        for f in calib_files:
            shutil.copy(f, calib_path / Path(f).name)

        total_count += len(image_files)
        print(
            f"✅ 类别 [{class_name}] 划分完成: Train={len(train_files)}, Val={len(val_files)}, Test={len(test_files)}, Calib={len(calib_files)}")

    print(f"\n🎉 数据集划分完成！总计 {total_count} 张图片。")
    print(f"📂 训练/验证/测试集输出: {output_path.resolve()}")
    print(f"🎯 量化校准集输出: {calib_path.resolve()} (共 {len(calibration_files)} 张)")

    if len(calibration_files) < 100:
        print(f"⚠️ 警告: 校准集数量较少 ({len(calibration_files)} 张)，可能导致 INT8 量化精度下降。")

    print(f"💡 提示: 校准集已从训练集抽取，分布具有代表性，可直接用于 TFLiteConverter 的 representative_dataset_gen。")


if __name__ == "__main__":
    split_and_copy()