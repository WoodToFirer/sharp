import os
import shutil
import random
from tqdm import tqdm


def split_data(root_dir="./image_after_classification", split_ratio=0.8):
    # 定义目标目录
    train_dir = os.path.join(root_dir, "train")
    test_dir = os.path.join(root_dir, "test")

    # 获取所有类别（排除已存在的 train/test）
    classes = [d for d in os.listdir(root_dir) if
               os.path.isdir(os.path.join(root_dir, d)) and d not in ['train', 'test']]

    for cls in classes:
        cls_path = os.path.join(root_dir, cls)
        images = [f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, f))]
        random.shuffle(images)

        split_idx = int(len(images) * split_ratio)
        train_images = images[:split_idx]
        test_images = images[split_idx:]

        # 创建目录
        os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(test_dir, cls), exist_ok=True)

        # 移动文件
        for img in tqdm(train_images, desc=f"Moving {cls} to train"):
            shutil.move(os.path.join(cls_path, img), os.path.join(train_dir, cls, img))
        for img in tqdm(test_images, desc=f"Moving {cls} to test"):
            shutil.move(os.path.join(cls_path, img), os.path.join(test_dir, cls, img))

        # 删除空的原始文件夹
        os.rmdir(cls_path)
    print("数据划分完成！")


if __name__ == "__main__":
    split_data()