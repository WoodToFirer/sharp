import os


class Config:
    # --- 基础路径配置 ---
    # 修改为你的实际数据路径
    TRAIN_DIR = "/hotdata_volatile/zhaotong26s/image_after_classification/train"
    TEST_DIR = "/hotdata_volatile/zhaotong26s/image_after_classification/test"

    # 基础输出目录
    BASE_SAVE_DIR = "./checkpoints"
    BASE_PLOT_DIR = "./outputs"

    # --- 实验控制 ---
    # 可选: "BASELINE", "FFN", "LORA", "ADALORA", "SHARP_LORA", "SHARP_ADALORA"
    EXP_MODE = "SHARP_ADALORA"

    # --- 模型配置 (Model Zoo) ---
    # 在这里定义不同模型的参数，支持自动切换
    MODEL_ZOO = {
        "dinov3_vitb16": {
            "path": "./weights/dinov3_vitb16",  # 本地路径
            "embed_dim": 768,
            "depth": 12,
            # SHARP 模式下的剪枝策略 (保留层, 目标层)
            "sharp_ref_layers": [0, 2, 4, 6, 8, 10],
            "sharp_target_layers": [1, 3, 5, 7, 9, 11]
        },
        "dinov3_vitl14": {
            "path": "./weights/dinov3_vitl14",
            "embed_dim": 1024,
            "depth": 24,
            # Large 模型有 24 层，SHARP 策略需相应调整
            "sharp_ref_layers": list(range(0, 24, 2)),  # 偶数层保留
            "sharp_target_layers": list(range(1, 24, 2))  # 奇数层替换
        }
    }

    # 当前使用的模型名称
    MODEL_NAME = "dinov3_vitb16"

    @classmethod
    def get_current_model_config(cls):
        return cls.MODEL_ZOO[cls.MODEL_NAME]

    @classmethod
    def get_save_path(cls):
        # 结构: ./checkpoints/dinov3_vitb16/sharp_adalora/
        path = os.path.join(cls.BASE_SAVE_DIR, cls.MODEL_NAME, cls.EXP_MODE.lower())
        os.makedirs(path, exist_ok=True)
        return path

    @classmethod
    def get_plot_path(cls):
        # 结构: ./outputs/dinov3_vitb16/sharp_adalora/
        path = os.path.join(cls.BASE_PLOT_DIR, cls.MODEL_NAME, cls.EXP_MODE.lower())
        os.makedirs(path, exist_ok=True)
        return path

    # --- 通用参数 ---
    NUM_CLASSES = 4
    IMG_SIZE = 224
    DEVICE = "cuda:2"  # 逻辑 ID，实际物理 ID 由外部 CUDA_VISIBLE_DEVICES 控制

    # --- PEFT 配置 ---
    LORA_RANK = 32
    LORA_ALPHA = 64
    LORA_DROPOUT = 0.1

    # AdaLoRA 特有
    ADALORA_INIT_RANK = 32
    ADALORA_TARGET_RANK = 8
    ADALORA_BETA1 = 0.85
    ADALORA_BETA2 = 0.85
    ADALORA_T_INIT = 100  # 预热步数
    ADALORA_T_FINAL = 800  # 结束剪枝步数
    ADALORA_DT = 10  # 剪枝频率

    # --- 训练超参数 ---
    SLW_EPOCHS = 30  # SHARP 专用第一阶段
    SFT_EPOCHS = 60  # 全局微调
    BATCH_SIZE = 128

    LR_SLW = 1e-3
    LR_SFT = 5e-5  # 基础微调学习率