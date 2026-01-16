from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import torch
from config import Config


def get_dataloaders():
    """
    针对超高分辨率医学图像优化的数据加载器
    1. 增加缩放尺度，保留微小病灶细节
    2. 使用 RandomResizedCrop 替代 CenterCrop，增加模型在非中心区域的鲁棒性
    3. 针对眼底图像增加旋转和色彩扰动增强
    """

    # 训练集预处理
    train_transform = transforms.Compose([
        # 1. 调整大小：先缩放到 256 (比 224 稍大)，方便后续做轻微的平移裁切
        # 这样既保留了全局结构，又允许一定的数据增强
        transforms.Resize((256, 256)),

        # 2. 随机裁切 224：起到平移增强的作用，同时去除边缘可能的黑边干扰
        transforms.RandomCrop(Config.IMG_SIZE),  # IMG_SIZE = 224

        # 3. 几何增强：眼底图是圆形结构，旋转非常有效
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(degrees=180),  # 眼底图可以大幅度旋转

        # 步骤4：色彩增强
        # 模拟不同眼底相机的亮度、对比度和色调差异
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),

        # 步骤5：转张量与标准化
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 测试集预处理：为了保证评估的确定性，通常使用 Resize + CenterCrop
    test_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 加载数据集
    train_dataset = datasets.ImageFolder(Config.TRAIN_DIR, transform=train_transform)
    test_dataset = datasets.ImageFolder(Config.TEST_DIR, transform=test_transform)

    # 抽取 10% 用于第一阶段 SLW (对齐训练)
    num_train = len(train_dataset)
    indices = np.arange(num_train)
    np.random.seed(42)
    np.random.shuffle(indices)
    slw_idx = indices[:int(0.1 * num_train)]
    slw_dataset = Subset(train_dataset, slw_idx)

    # 针对高分辨率图像解码，设置较高的 num_workers
    # pin_memory=True 可以加快 GPU 数据拷贝速度
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=32,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True  # 保持 worker 进程，减少 Epoch 切换开销
    )

    slw_loader = DataLoader(
        slw_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=32,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=16
    )

    return slw_loader, train_loader, test_loader