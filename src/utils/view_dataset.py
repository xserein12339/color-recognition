import os
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk


class DatasetViewer:
    def __init__(self, root, dataset_dir):
        self.root = root
        self.root.title("颜色识别数据集快速浏览器")
        self.root.geometry("800x600")

        self.dataset_dir = dataset_dir
        self.image_paths = []
        self.current_index = 0
        self.photo_img = None

        # 绑定键盘左右箭头事件
        self.root.bind('<Left>', self.show_prev_image)
        self.root.bind('<Right>', self.show_next_image)
        self.root.bind('<Escape>', lambda e: self.root.quit())

        # 界面布局
        self.top_frame = ttk.Frame(self.root)
        self.top_frame.pack(pady=5)

        self.info_label = ttk.Label(self.top_frame, text="正在加载...", font=("Ubuntu", 14, "bold"))
        self.info_label.pack()

        self.canvas = tk.Canvas(self.root, bg="gray20")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.bottom_frame = ttk.Frame(self.root)
        self.bottom_frame.pack(pady=5)

        ttk.Button(self.bottom_frame, text="上一张 (←)", command=self.show_prev_image).pack(side=tk.LEFT, padx=10)
        ttk.Button(self.bottom_frame, text="下一张 (→)", command=self.show_next_image).pack(side=tk.LEFT, padx=10)

        self.load_all_images()

    def load_all_images(self):
        """递归遍历所有子文件夹，收集图片路径"""
        valid_exts = ('.png', '.jpg', '.jpeg', '.bmp')
        for dirpath, _, filenames in os.walk(self.dataset_dir):
            for f in sorted(filenames):
                if f.lower().endswith(valid_exts):
                    self.image_paths.append(os.path.join(dirpath, f))

        if not self.image_paths:
            self.info_label.config(text="❌ 未找到任何图片！")
            return

        self.show_image()

    def show_image(self):
        if not self.image_paths:
            return

        img_path = self.image_paths[self.current_index]
        # 提取所属的类别文件夹名称 (例如 black, red)
        category = os.path.basename(os.path.dirname(img_path))
        file_name = os.path.basename(img_path)

        try:
            # 使用 Pillow 读取并自适应缩放
            img = Image.open(img_path)
            img.thumbnail((760, 500), Image.Resampling.LANCZOS)

            self.photo_img = ImageTk.PhotoImage(img)

            # 更新画布
            self.canvas.delete("all")
            self.canvas.create_image(380, 250, image=self.photo_img)

            # 更新顶部信息栏，高亮显示类别
            self.info_label.config(
                text=f"【类别: {category.upper()}】 | {file_name} ({self.current_index + 1}/{len(self.image_paths)})")

        except Exception as e:
            self.info_label.config(text=f"❌ 读取失败: {file_name} - {e}")

    def show_prev_image(self, event=None):
        if self.current_index > 0:
            self.current_index -= 1
            self.show_image()

    def show_next_image(self, event=None):
        if self.current_index < len(self.image_paths) - 1:
            self.current_index += 1
            self.show_image()


if __name__ == "__main__":
    # 替换为你的实际数据集路径
    DATASET_PATH = "../mydata/training_dataset_final"

    if not os.path.exists(DATASET_PATH):
        print(f"❌ 错误: 找不到目录 {DATASET_PATH}")
    else:
        root = tk.Tk()
        app = DatasetViewer(root, DATASET_PATH)
        root.mainloop()