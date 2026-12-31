import kagglehub
import os
import shutil

target_dir = "../mydata"
os.makedirs(target_dir, exist_ok=True)

cache_path = kagglehub.dataset_download("adikurniawan/color-dataset-for-color-recognition")

target_path = shutil.move(cache_path, target_dir)
print("Path to dataset files:", target_path)