import os
import torch

class Config:
    # 路径配置
    TRAIN_DIR = "/hotdata_volatile/zhaotong26s/image_after_classification/train"
    TEST_DIR = "/hotdata_volatile/zhaotong26s/image_after_classification/test"
    SAVE_DIR = "./checkpoints"
    PLOT_DIR = "./outputs"

    # 实验模式: "BASELINE", "SHARP_LORA", "SHARP_ADALORA,FFN"
    EXP_MODE = "FFN"

    @staticmethod
    def get_save_path():
        path = os.path.join(Config.SAVE_DIR, Config.EXP_MODE.lower())
        os.makedirs(path, exist_ok=True)
        return path

    @staticmethod
    def get_plot_path():
        path = os.path.join(Config.PLOT_DIR, Config.EXP_MODE.lower())
        os.makedirs(path, exist_ok=True)
        return path

    # 模型配置
    MODEL_NAME = 'vit_base_patch16_224'
    FEATURE_DIM = 768
    NUM_CLASSES = 4
    IMG_SIZE = 224

    # --- [关键修改] SHARP 策略 ---
    # ViT-Base 只有 12 层 (0-11)。
    REF_LAYERS = [0,2,4,6,8,10]
    TARGET_LAYERS = [1,3,5,7,9,11]

    # AdaLoRA 配置
    LORA_RANK = 32  # 稍微增加 Rank 以补偿整层被移除的信息损失

    # 训练超参数
    SLW_EPOCHS = 30   # 快速对齐
    SFT_EPOCHS = 60   # 全局微调
    BATCH_SIZE = 128
    LR_SLW = 1e-3
    LR_SFT = 5e-5     # SFT 学习率调小，防止破坏预训练权重
    DEVICE = "cuda:3"