import cv2
import numpy as np
import albumentations as A
from pathlib import Path

# ================= 配置区域 =================
INPUT_DIR = "../mydata/training_dataset"
OUTPUT_DIR = "../mydata/training_dataset_augmented"
AUGMENT_TIMES = 20  # 包含原图在内，总共生成 20 张（1张原图 + 19张增强）
# ===========================================

def get_augmentation_pipeline():
    """
    纯数据增强流水线 (不包含任何 Resize/Crop 操作)
    针对颜色识别任务与 STM32 端侧部署特性进行了深度优化
    """
    return A.Compose([
        # 1. 几何变换 (保持原图尺寸，模拟物体摆放角度)
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT, p=0.5),

        # 2. 光照与色彩扰动 (严格控制 hue 防止颜色类别混淆)
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05, p=0.8),
        A.RandomGamma(gamma_limit=(70, 130), p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),

        # 3. 模拟传感器噪声 (适配新版 Albumentations)
        A.GaussNoise(std_range=(0.01, 0.03), p=0.5),

        # 4. 模拟局部遮挡/像素丢失
        # 【核心修复】移除了 fill_value=0，防止大面积纯黑像素干扰后续 INT8 量化的激活值校准
        A.CoarseDropout(
            holes_number=3,
            height=(0.05, 0.15),
            width=(0.05, 0.15),
            p=0.2
        ),
    ])


def augment_dataset():
    input_path = Path(INPUT_DIR)
    output_path = Path(OUTPUT_DIR)

    if not input_path.exists():
        print(f"❌ 错误: 找不到输入目录 {INPUT_DIR}")
        return

    transform = get_augmentation_pipeline()
    total_augmented = 0

    # 遍历每个类别目录
    for class_dir in input_path.iterdir():
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name
        class_output_dir = output_path / class_name
        class_output_dir.mkdir(parents=True, exist_ok=True)

        # 【核心逻辑】将计数器移入类别循环内部，确保每个类别的编号都独立从 1 开始
        class_img_counter = 1

        # 同时读取 PNG 和 JPG 格式图片，并按文件名排序保证处理顺序一致
        image_files = list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpg"))
        image_files = sorted(image_files, key=lambda x: x.name)

        print(f"🔄 正在增强类别: {class_name} (共 {len(image_files)} 张原图)...")

        for img_file in image_files:
            image = cv2.imread(str(img_file), cv2.IMREAD_UNCHANGED)
            if image is None:
                print(f"  ⚠️ 警告: 无法读取图片 {img_file.name}，已跳过。")
                continue

            # 处理可能带有 Alpha 通道的 PNG 图片 (BGRA -> BGR)
            if len(image.shape) == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

            # OpenCV 默认读取为 BGR，Albumentations 需要 RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # 步骤 0：先保存原图直通
            try:
                orig_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                save_name_orig = f"{class_name}_{class_img_counter}.png"
                cv2.imwrite(str(class_output_dir / save_name_orig), orig_bgr)
                total_augmented += 1
                class_img_counter += 1
            except Exception as e:
                print(f"  ❌ 保存原图失败 {img_file.name}: {e}")

            # 步骤 1~19：执行增强
            for i in range(1, AUGMENT_TIMES):
                try:
                    augmented = transform(image=image)
                    aug_img = augmented['image']

                    # 确保数据类型为 uint8
                    if aug_img.dtype != np.uint8:
                        aug_img = np.clip(aug_img, 0, 255).astype(np.uint8)

                    # 转换回 BGR 供 OpenCV 保存
                    aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)

                    save_name = f"{class_name}_{class_img_counter}.png"
                    cv2.imwrite(str(class_output_dir / save_name), aug_img_bgr)

                    total_augmented += 1
                    class_img_counter += 1

                except Exception as e:
                    print(f"  ❌ 增强失败 {img_file.name} (第 {i} 次): {e}")

    print(f"\n✅ 纯数据增强完成！共生成 {total_augmented} 张图片（含原图直通）。")
    print(f"📂 输出目录: {output_path.resolve()}")
    print(f"💡 下一步: 请运行 `python resolution_change.py` 统一分辨率。")


if __name__ == "__main__":
    augment_dataset()