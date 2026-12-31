import cv2
from pathlib import Path

# ================= 配置区域 =================
INPUT_DIR = "../mydata/training_dataset_augmented"
OUTPUT_DIR = "../mydata/training_dataset_final"
TARGET_SIZE = 96  # 目标尺寸 96x96


# ===========================================

def resize_short_edge_and_center_crop(image, target_size):
    """
    按短边等比例缩放至目标尺寸，然后中心裁剪（完美适配纯色数据集与端侧部署）
    """
    h, w = image.shape[:2]

    # 1. 计算缩放比例（取短边缩放至 target_size）
    scale = target_size / min(h, w)
    new_w, new_h = int(w * scale), int(h * scale)

    # 2. 等比例缩放（使用 INTER_LINEAR 与端侧 C 库对齐）
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # 3. 计算中心裁剪的起始坐标
    # 缩放后，短边等于 target_size，长边 >= target_size
    start_x = (new_w - target_size) // 2
    start_y = (new_h - target_size) // 2

    # 4. 执行中心裁剪（纯内存切片，端侧实现极快）
    cropped = resized[start_y:start_y + target_size, start_x:start_x + target_size]

    return cropped


def process_dataset():
    input_path = Path(INPUT_DIR)
    output_path = Path(OUTPUT_DIR)

    if not input_path.exists():
        print(f"❌ 错误: 找不到输入目录 {INPUT_DIR}")
        return

    total_processed = 0

    # 遍历每个类别目录
    for class_dir in input_path.iterdir():
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name
        class_output_dir = output_path / class_name
        class_output_dir.mkdir(parents=True, exist_ok=True)

        image_files = list(class_dir.glob("*.png"))
        print(f"🔄 正在处理类别: {class_name} (共 {len(image_files)} 张图片)...")

        for img_file in image_files:
            image = cv2.imread(str(img_file), cv2.IMREAD_UNCHANGED)
            if image is None:
                print(f"  ⚠️ 警告: 无法读取图片 {img_file.name}，已跳过。")
                continue

            # 处理可能带有 Alpha 通道的 PNG 图片 (BGRA -> BGR)
            if len(image.shape) == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

            # 核心处理：短边缩放 + 中心裁剪
            processed_img = resize_short_edge_and_center_crop(image, TARGET_SIZE)

            save_path = class_output_dir / img_file.name
            cv2.imwrite(str(save_path), processed_img)
            total_processed += 1

    print(f"\n✅ 分辨率统一完成！共处理 {total_processed} 张图片。")
    print(f"📂 最终输出目录: {output_path.resolve()}")


if __name__ == "__main__":
    process_dataset()