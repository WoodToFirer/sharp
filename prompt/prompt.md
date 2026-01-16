# Table of Contents
- C:\Users\26386\Desktop\sharp_\.gitignore
- C:\Users\26386\Desktop\sharp_\compare_models.py
- C:\Users\26386\Desktop\sharp_\config.py
- C:\Users\26386\Desktop\sharp_\dataset.py
- C:\Users\26386\Desktop\sharp_\main.py
- C:\Users\26386\Desktop\sharp_\model_lib.py
- C:\Users\26386\Desktop\sharp_\plot_results.py
- C:\Users\26386\Desktop\sharp_\run_all.py
- C:\Users\26386\Desktop\sharp_\split_dataset.py
- C:\Users\26386\Desktop\sharp_\train_sft.py
- C:\Users\26386\Desktop\sharp_\train_slw.py

## File: C:\Users\26386\Desktop\sharp_\.gitignore

- Extension: 
- Language: unknown
- Size: 66 bytes
- Created: 2026-01-16 10:09:37
- Modified: 2026-01-16 10:11:08

### Code

```unknown
.idea/
checkpoints/
weights/
outputs/
image_after_classification/

```

## File: C:\Users\26386\Desktop\sharp_\compare_models.py

- Extension: .py
- Language: python
- Size: 6417 bytes
- Created: 2026-01-14 19:25:29
- Modified: 2026-01-16 12:22:47

### Code

```python
import os
import torch
import thop
import pandas as pd
from transformers import AutoModel
import copy
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

target_gpu_index = "0"
from config import Config

try:
    if "cuda" in Config.DEVICE:
        gpu_id = Config.DEVICE.split(":")[-1]
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
        target_gpu_index = "0"
except:
    pass

from model_lib import SHARPViT
from dataset import get_dataloaders

# 比较列表
MODES = ["BASELINE", "LORA", "ADALORA", "SHARP_LORA", "SHARP_ADALORA", "FFN"]


def calculate_flops_and_params(model, mode):
    """精确计算 FLOPs 和 有效参数量 (环境隔离版)"""
    model.eval()
    device = next(model.parameters()).device
    dummy_input = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE).to(device)

    # 1. 计算 FLOPs
    try:
        macs, _ = thop.profile(model, inputs=(dummy_input,), verbose=False)
        gflops = (2 * macs) / 1e9
    except Exception as e:
        print(f"[Warning] FLOPs calculation failed for {mode}: {e}")
        gflops = 0.0

    # 2. 计算参数量 (排除 SHARP 模式下跳过的层)
    total_params = 0
    skipped_layers = []

    if "SHARP" in mode:
        model_conf = Config.get_current_model_config()
        skipped_layers = model_conf.get('sharp_target_layers', [])

    for name, param in model.named_parameters():
        is_skipped = False
        if "SHARP" in mode:
            # 检查参数名是否包含 blocks.X
            parts = name.split('.')
            for part in parts:
                if part.isdigit():
                    layer_idx = int(part)
                    if f"blocks.{layer_idx}" in name or f"layers.{layer_idx}" in name:
                        if layer_idx in skipped_layers:
                            is_skipped = True
                    break

        if not is_skipped:
            total_params += param.numel()

    return gflops, total_params / 1e6


def plot_comparison(df, save_dir):
    """
    绘制 2x2 的对比图：
    | Accuracy | F1 Score |
    | GFLOPs   | Params   |
    """
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Model Comparison: {Config.MODEL_NAME}', fontsize=16)

    # 定义绘制顺序和颜色
    metrics = [
        ('Accuracy', 'Accuracy (%)', 'Blues_d'),
        ('F1', 'F1 Score', 'Greens_d'),
        ('GFLOPs', 'GFLOPs (Lower is Better)', 'Reds_d'),
        ('Params (M)', 'Params (M) (Lower is Better)', 'Purples_d')
    ]

    for idx, (col, title, palette) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        sns.barplot(data=df, x='Model', y=col, ax=ax, palette=palette, hue='Model', legend=False)

        ax.set_title(title, fontsize=14)
        ax.set_xlabel('')
        ax.tick_params(axis='x', rotation=45)

        # 在柱状图上方添加数值标签
        for p in ax.patches:
            height = p.get_height()
            ax.text(p.get_x() + p.get_width() / 2., height + 0.01 * height,
                    f'{height:.2f}', ha="center", fontsize=10, color='black')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])  # 调整布局给 suptitle 留空间

    img_path = os.path.join(save_dir, "comprehensive_comparison.png")
    plt.savefig(img_path, dpi=300)
    print(f"Comparison plot saved to {img_path}")
    plt.close()


def main():
    Config.DEVICE = f"cuda:{target_gpu_index}" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {Config.DEVICE}")

    # 1. 确定保存路径 (修改为: outputs/model_name/)
    output_dir = os.path.join(Config.BASE_PLOT_DIR, Config.MODEL_NAME)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Results will be saved to: {output_dir}")

    _, _, test_loader = get_dataloaders()

    print(f"Loading Base: {Config.MODEL_NAME}")
    conf = Config.get_current_model_config()
    base_model = AutoModel.from_pretrained(conf['path'], local_files_only=True, trust_remote_code=True)

    results = []

    for mode in MODES:
        print(f"\n--- Evaluating {mode} ---")
        Config.EXP_MODE = mode

        model = SHARPViT(copy.deepcopy(base_model))

        # 修正路径读取逻辑
        ckpt_path = os.path.join(Config.BASE_SAVE_DIR, Config.MODEL_NAME, mode.lower(), f"{mode.lower()}_final.pth")

        if os.path.exists(ckpt_path):
            print(f"Loading weights from {ckpt_path}")
            state_dict = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(state_dict, strict=False)
        else:
            print(f"[Warning] No checkpoint found for {mode}, using random init!")

        model.to(Config.DEVICE)
        model.eval()

        # --- 计算 FLOPs (隔离环境) ---
        print("  -> Calculating FLOPs & Params...")
        model_profiling = copy.deepcopy(model)
        gflops, params = calculate_flops_and_params(model_profiling, mode)
        del model_profiling
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        # --- 推理 ---
        print("  -> Running Inference...")
        y_true, y_pred = [], []
        with torch.no_grad():
            for imgs, labels in tqdm(test_loader, desc="Testing"):
                imgs = imgs.to(Config.DEVICE)
                outputs = model(imgs)
                if isinstance(outputs, dict): outputs = outputs['logits']
                preds = outputs.argmax(1)
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())

        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='weighted')

        results.append({
            "Model": mode,
            "Accuracy": acc * 100,
            "F1": f1,
            "GFLOPs": gflops,
            "Params (M)": params
        })
        print(f"  -> Acc: {acc:.4f}, GFLOPs: {gflops:.2f}")

    # 保存 Excel
    df = pd.DataFrame(results)
    excel_path = os.path.join(output_dir, "final_comparison.xlsx")
    df.to_excel(excel_path, index=False)
    print(f"\nExcel results saved to {excel_path}")
    print(df)

    # 保存 4合1 图表
    plot_comparison(df, output_dir)


if __name__ == "__main__":
    main()
```

## File: C:\Users\26386\Desktop\sharp_\config.py

- Extension: .py
- Language: python
- Size: 2885 bytes
- Created: 2026-01-12 19:24:14
- Modified: 2026-01-16 16:47:02

### Code

```python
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
    EXP_MODE = "SHARP_LORA"

    # --- 模型配置 (Model Zoo) ---
    MODEL_ZOO = {
        "dinov3_vitb16": {
            "path": "./weights/dinov3_vitb16",
            "embed_dim": 768,
            "depth": 12,
            "sharp_ref_layers": list(range(0, 12, 2)),  # 偶数层保留
            "sharp_target_layers": list(range(1, 12, 2))  # 奇数层替换
        },
        "dinov3_vitl14": {
            "path": "./weights/dinov3_vitl14",
            "embed_dim": 1024,
            "depth": 24,
            "sharp_ref_layers": list(range(0, 24, 2)),  # 偶数层保留
            "sharp_target_layers": list(range(1, 24, 2))  # 奇数层替换
        },
        "dinov3-vit7b16": {
            "path": "./weights/dinov3-vit7b16",
            "embed_dim": 768,
            "depth": 12,
            "sharp_ref_layers": list(range(0, 12, 2)),  # 偶数层保留
            "sharp_target_layers": list(range(1, 12, 2))  # 奇数层替换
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
    LR_SFT = 2e-4  # 基础微调学习率
```

## File: C:\Users\26386\Desktop\sharp_\dataset.py

- Extension: .py
- Language: python
- Size: 3127 bytes
- Created: 2026-01-12 19:25:03
- Modified: 2026-01-16 16:10:07

### Code

```python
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
        num_workers=8
    )

    return slw_loader, train_loader, test_loader
```

## File: C:\Users\26386\Desktop\sharp_\main.py

- Extension: .py
- Language: python
- Size: 1704 bytes
- Created: 2026-01-12 17:50:06
- Modified: 2026-01-16 15:43:59

### Code

```python
import torch
import os
import copy
from transformers import AutoModel
from config import Config
from model_lib import SHARPViT
from dataset import get_dataloaders
from train_slw import run_slw
from train_sft import run_sft
from config import Config


def main():
    # 打印当前配置
    conf = Config.get_current_model_config()
    print(f"Current Model: {Config.MODEL_NAME}")
    print(f"Model Path: {conf['path']}")
    print(f"Experiment Mode: {Config.EXP_MODE}")

    save_path = Config.get_save_path()
    print(f"Save Dir: {save_path}")

    # 1. 加载本地权重
    base_model = AutoModel.from_pretrained(
        conf['path'],
        local_files_only=True,
        trust_remote_code=True
    ).to(Config.DEVICE)

    # 2. 原始模型副本 (仅 SHARP 模式且需要 SLW 时)
    original_model = None
    if "SHARP" in Config.EXP_MODE:
        original_model = copy.deepcopy(base_model)
        original_model.eval()
        for p in original_model.parameters(): p.requires_grad = False

    # 3. 初始化 SHARP/PEFT 模型
    sharp_model = SHARPViT(base_model).to(Config.DEVICE)

    # 4. 数据
    slw_loader, train_loader, test_loader = get_dataloaders()

    # 5. 训练流
    # SHARP 模式需要先跑 SLW
    if "SHARP" in Config.EXP_MODE:
        run_slw(sharp_model, original_model, slw_loader)
        run_sft(sharp_model, train_loader)

    # 其他模式 (LORA, ADALORA, FFN, BASELINE) 直接跑 SFT
    else:
        run_sft(sharp_model, train_loader)

    # 保存
    torch.save(sharp_model.state_dict(), os.path.join(save_path, f"{Config.EXP_MODE.lower()}_final.pth"))


if __name__ == "__main__":
    main()
```

## File: C:\Users\26386\Desktop\sharp_\model_lib.py

- Extension: .py
- Language: python
- Size: 6936 bytes
- Created: 2026-01-12 19:24:50
- Modified: 2026-01-16 11:01:43

### Code

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config


class AdaLoRALayer(nn.Module):
    """
    真正的 AdaLoRA 实现: W = P * Lambda * Q
    维护奇异值的敏感度并进行动态 Rank 分配
    """

    def __init__(self, in_features, out_features, rank=Config.ADALORA_INIT_RANK):
        super().__init__()
        self.rank = rank
        self.in_features = in_features
        self.out_features = out_features

        # SVD Components
        # P: [In, Rank], Q: [Rank, Out], Lambda: [Rank]
        self.lora_P = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_Q = nn.Parameter(torch.zeros(rank, out_features))
        self.rank_scale = nn.Parameter(torch.randn(rank) * 0.01 + 1.0)  # Lambda (Singular Values)

        self.scaling = Config.LORA_ALPHA / rank

        # Sensitivity Tracking (不参与梯度更新)
        self.register_buffer('sensitivity', torch.zeros(rank))
        self.register_buffer('mask', torch.ones(rank))  # 1 表示保留，0 表示剪枝

    def forward(self, x):
        # x: [..., In]
        # masked_lambda = Lambda * Mask
        effective_lambda = self.rank_scale * self.mask

        # W_delta = P @ diag(Lambda) @ Q
        # 优化计算顺序: x @ P -> * Lambda -> @ Q
        x_mapped = x @ self.lora_P
        x_scaled = x_mapped * effective_lambda.view(1, 1, -1)  # Broadcasting
        delta = x_scaled @ self.lora_Q

        return delta * self.scaling

    def update_sensitivity(self):
        """计算当前 step 的敏感度 (Magnitude * Gradient)"""
        # I_k = |Lambda_k * Grad_Lambda_k| + ...
        # 这里简化为对 Lambda 的敏感度
        if self.rank_scale.grad is not None:
            s = (self.rank_scale * self.rank_scale.grad).abs().detach()
            # 指数移动平均
            beta = Config.ADALORA_BETA1
            self.sensitivity = beta * self.sensitivity + (1 - beta) * s


class LoRALayer(nn.Module):
    """标准 LoRA 实现: W = A * B"""

    def __init__(self, in_features, out_features, rank=Config.LORA_RANK):
        super().__init__()
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        self.scaling = Config.LORA_ALPHA / rank

    def forward(self, x):
        return (x @ self.lora_A @ self.lora_B) * self.scaling


class SHARPViT(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        # 适配不同库 (timm vs transformers)
        self.internal = getattr(self.base_model, 'timm_model', self.base_model)

        model_conf = Config.get_current_model_config()
        self.embed_dim = model_conf['embed_dim']
        self.target_layers = model_conf.get('sharp_target_layers', [])

        # 1. 冻结骨干
        for param in self.base_model.parameters():
            param.requires_grad = (Config.EXP_MODE == "FFN")

        # 2. 替换/初始化分类头
        self._init_head()

        # 3. 初始化 PEFT 组件 (LoRA / AdaLoRA / SHARP)
        self.adapters = nn.ModuleDict()
        self.intermediate_outputs = {}

        self._setup_architecture()

    def _init_head(self):
        head_attr = None
        for attr in ['head', 'fc', 'classifier']:
            if hasattr(self.internal, attr):
                head_attr = attr
                break
        if head_attr:
            old_layer = getattr(self.internal, head_attr)
            in_f = old_layer.in_features if isinstance(old_layer, nn.Linear) else self.embed_dim
            self.classifier_head = nn.Linear(in_f, Config.NUM_CLASSES)
            setattr(self.internal, head_attr, self.classifier_head)
        else:
            self.classifier_head = nn.Linear(self.embed_dim, Config.NUM_CLASSES)

    def _setup_architecture(self):
        """根据模式决定网络结构"""
        mode = Config.EXP_MODE

        # 获取 Blocks
        if hasattr(self.internal, 'blocks'):
            blocks = self.internal.blocks
        elif hasattr(self.internal, 'layers'):
            blocks = self.internal.layers
        else:
            blocks = list(self.internal.children())[0]
        self.blocks = blocks

        # 逻辑分支
        if "SHARP" in mode:
            # SHARP 模式：跳过某些层，用 Adapter 替代
            # Adapter 插入在 target_layers 的位置
            for i in self.target_layers:
                if "ADALORA" in mode:
                    self.adapters[str(i)] = AdaLoRALayer(self.embed_dim, self.embed_dim)
                else:
                    self.adapters[str(i)] = LoRALayer(self.embed_dim, self.embed_dim)

        elif mode in ["LORA", "ADALORA"]:
            # 标准 PEFT 模式：所有层都保留，Adapter 并联在 ATTN/MLP 旁 (这里简化为 Block 旁路)
            # 为了通用性，我们在每一层 Block 后并联一个 Adapter
            for i in range(len(self.blocks)):
                if mode == "ADALORA":
                    self.adapters[str(i)] = AdaLoRALayer(self.embed_dim, self.embed_dim)
                else:
                    self.adapters[str(i)] = LoRALayer(self.embed_dim, self.embed_dim)

    def forward(self, x):
        # Embedding
        m = self.internal
        x = m.patch_embed(x)
        x = m._pos_embed(x)
        if hasattr(m, 'patch_drop'): x = m.patch_drop(x)

        self.intermediate_outputs = {}  # 清空 Cache

        for i, block in enumerate(self.blocks):
            layer_id = str(i)

            # --- 分支逻辑 ---
            if "SHARP" in Config.EXP_MODE:
                if i in self.target_layers:
                    # SHARP: 跳过 Block，只跑 Adapter
                    adapter_out = self.adapters[layer_id](x)
                    x = x + adapter_out  # Residual
                    self.intermediate_outputs[i] = x  # 记录用于 SLW
                else:
                    # 保留层
                    x = block(x)

            elif Config.EXP_MODE in ["LORA", "ADALORA"]:
                # Standard PEFT: Block + Adapter
                block_out = block(x)
                if layer_id in self.adapters:
                    adapter_out = self.adapters[layer_id](x)
                    x = block_out + adapter_out
                else:
                    x = block_out

            else:
                # Baseline / FFN
                x = block(x)

        x = m.norm(x)

        # Pooling & Head
        if hasattr(m, 'forward_head'):
            return m.forward_head(x)
        else:
            if hasattr(m, 'global_pool') and m.global_pool == 'avg':
                x = x[:, 1:].mean(dim=1)
            else:
                x = x[:, 0]
            return self.classifier_head(x)
```

## File: C:\Users\26386\Desktop\sharp_\plot_results.py

- Extension: .py
- Language: python
- Size: 2008 bytes
- Created: 2026-01-13 20:03:38
- Modified: 2026-01-14 12:49:53

### Code

```python
import matplotlib.pyplot as plt
import pandas as pd
import os


def save_plot(history, title, filename, save_dir="./outputs", color='blue'):
    """第一阶段 SLW 使用：仅记录 Loss"""
    os.makedirs(save_dir, exist_ok=True)
    epochs = list(range(1, len(history) + 1))

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history, marker='o', color=color, label='Loss')
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.grid(True)
    plt.legend()

    plt.savefig(os.path.join(save_dir, f"{filename}.png"))
    plt.close()

    # 保存数据到 Excel
    df = pd.DataFrame({'Epoch': epochs, 'Loss': history})
    df.to_excel(os.path.join(save_dir, f"{filename}.xlsx"), index=False)


def save_double_axes_plot(loss_history, acc_history, title, filename, save_dir="./outputs"):
    """第二阶段 SFT 使用：同时记录 Loss (左轴) 和 Accuracy (右轴)"""
    os.makedirs(save_dir, exist_ok=True)
    epochs = list(range(1, len(loss_history) + 1))

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # 绘制 Loss 曲线 (左轴)
    color_loss = 'tab:red'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color=color_loss)
    ax1.plot(epochs, loss_history, color=color_loss, marker='o', label='Train Loss')
    ax1.tick_params(axis='y', labelcolor=color_loss)

    # 创建共用 x 轴的右轴绘制 Accuracy
    ax2 = ax1.twinx()
    color_acc = 'tab:blue'
    ax2.set_ylabel('Accuracy (%)', color=color_acc)
    ax2.plot(epochs, acc_history, color=color_acc, marker='s', label='Test Accuracy')
    ax2.tick_params(axis='y', labelcolor=color_acc)

    plt.title(title)
    fig.tight_layout()

    plt.savefig(os.path.join(save_dir, f"{filename}.png"))
    plt.close()

    # 保存数据到 Excel
    df = pd.DataFrame({
        'Epoch': epochs,
        'Loss': loss_history,
        'Accuracy': acc_history
    })
    df.to_excel(os.path.join(save_dir, f"{filename}.xlsx"), index=False)
```

## File: C:\Users\26386\Desktop\sharp_\run_all.py

- Extension: .py
- Language: python
- Size: 2409 bytes
- Created: 2026-01-16 16:20:35
- Modified: 2026-01-16 18:10:13

### Code

```python
import torch
import gc
import time
import sys
from config import Config
from main import main

# 定义你想要运行的所有模式
# 注意：顺序可以根据需要调整，建议先跑简单的，再跑复杂的
MODES_TO_RUN = [
    # "BASELINE",
    "LORA",
    "ADALORA",
    "SHARP_LORA",
    "SHARP_ADALORA",
    "FFN"
]


def clean_memory():
    """强制清理显存和垃圾回收"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()


def run_pipeline():
    total_start_time = time.time()
    success_modes = []
    failed_modes = []

    print(f"   Automated Training Pipeline")
    print(f"   Target Device: {Config.DEVICE}")
    print(f"   Modes to run: {MODES_TO_RUN}")

    for mode in MODES_TO_RUN:
        mode_start_time = time.time()
        print(f"\n>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        print(f"   [START] Training Mode: {mode}")
        print(f"<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")

        try:
            # 1. 动态修改全局配置
            Config.EXP_MODE = mode

            # 2. 清理之前的显存残留
            clean_memory()

            # 3. 运行主程序
            # 注意：main() 里面已经包含了保存逻辑，不需要额外处理
            main()

            success_modes.append(mode)
            print(f"\n[SUCCESS] Mode {mode} finished.")

        except Exception as e:
            print(f"\n[ERROR] Mode {mode} failed with error:")
            print(e)
            import traceback
            traceback.print_exc()
            failed_modes.append(mode)

        finally:
            # 4. 再次清理显存，确保下一个模式有干净的环境
            clean_memory()

            elapsed = time.time() - mode_start_time
            print(f"[INFO] Time elapsed for {mode}: {elapsed / 60:.2f} mins")
            print("---------------------------------------------------\n")

    # --- 最终总结 ---
    total_time = time.time() - total_start_time
    print(f"   Pipeline Completed in {total_time / 3600:.2f} hours")
    print(f"   Successful Modes: {success_modes}")
    print(f"   Failed Modes:     {failed_modes}")


if __name__ == "__main__":
    # 确保 Python 路径包含当前目录
    sys.path.append(".")
    run_pipeline()
```

## File: C:\Users\26386\Desktop\sharp_\split_dataset.py

- Extension: .py
- Language: python
- Size: 1464 bytes
- Created: 2026-01-13 15:29:37
- Modified: 2026-01-13 16:24:39

### Code

```python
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
```

## File: C:\Users\26386\Desktop\sharp_\train_sft.py

- Extension: .py
- Language: python
- Size: 3913 bytes
- Created: 2026-01-12 19:25:32
- Modified: 2026-01-16 17:16:26

### Code

```python
import torch
import numpy as np
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from config import Config
from plot_results import save_double_axes_plot


def update_adalora_ranks(model, global_step):
    """AdaLoRA 核心：根据敏感度剪枝 Rank (保持不变)"""
    if "ADALORA" not in Config.EXP_MODE:
        return

    # 检查是否在剪枝时间窗口内
    if not (Config.ADALORA_T_INIT < global_step < Config.ADALORA_T_FINAL):
        return
    if global_step % Config.ADALORA_DT != 0:
        return

    all_sensitivity = []
    layers = []
    for module in model.modules():
        if hasattr(module, 'sensitivity') and hasattr(module, 'mask'):
            module.update_sensitivity()
            all_sensitivity.append(module.sensitivity)
            layers.append(module)

    if not all_sensitivity: return

    concat_sens = torch.cat(all_sensitivity)
    t = global_step
    t0 = Config.ADALORA_T_INIT
    tf = Config.ADALORA_T_FINAL

    current_budget_ratio = 1.0 - (1.0 - Config.ADALORA_TARGET_RANK / Config.ADALORA_INIT_RANK) * \
                           ((t - t0) / (tf - t0))

    total_ranks = concat_sens.numel()
    keep_k = int(total_ranks * current_budget_ratio)

    if keep_k >= total_ranks: return

    sorted_sens, _ = torch.sort(concat_sens, descending=True)
    threshold = sorted_sens[keep_k]

    with torch.no_grad():
        for layer in layers:
            layer.mask.data = (layer.sensitivity >= threshold).float()


def run_sft(model, loader):
    print(f"--- Starting SFT (Mode: {Config.EXP_MODE}) ---")
    model.train()

    # 参数组设置
    params = []
    if Config.EXP_MODE == "FFN":
        params = list(model.parameters())
    elif Config.EXP_MODE == "BASELINE":
        params = list(model.classifier_head.parameters())
    else:
        # LoRA / SHARP / AdaLoRA
        params = list(model.adapters.parameters()) + list(model.classifier_head.parameters())

    optimizer = torch.optim.AdamW(params, lr=Config.LR_SFT)

    # mode='min': 当监测指标(loss)不再下降时触发
    # factor=0.5: 每次触发将学习率减半
    # patience=2: 容忍 2 个 epoch 不下降，第 3 个 epoch 还不降就降学习率
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=1, min_lr=1e-6)

    criterion = torch.nn.CrossEntropyLoss()

    loss_hist, acc_hist = [], []
    global_step = 0

    for epoch in range(Config.SFT_EPOCHS):
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}")
        total_loss, correct, total = 0, 0, 0

        for imgs, labels in pbar:
            imgs, labels = imgs.to(Config.DEVICE), labels.to(Config.DEVICE)
            global_step += 1

            optimizer.zero_grad()
            outputs = model(imgs)
            if isinstance(outputs, dict): outputs = outputs['logits']

            loss = criterion(outputs, labels)
            loss.backward()

            # --- AdaLoRA Hook ---
            update_adalora_ranks(model, global_step)

            optimizer.step()

            total_loss += loss.item()
            _, preds = outputs.max(1)
            total += labels.size(0)
            correct += preds.eq(labels).sum().item()

            current_lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{100. * correct / total:.2f}%",
                lr=f"{current_lr:.2e}"
            )

        # 计算本 Epoch 平均 Loss
        epoch_avg_loss = total_loss / len(loader)
        epoch_acc = 100. * correct / total

        scheduler.step(epoch_avg_loss)

        loss_hist.append(epoch_avg_loss)
        acc_hist.append(epoch_acc)

    # 保存
    save_double_axes_plot(loss_hist, acc_hist, "SFT Training", "sft_metrics", Config.get_plot_path())
```

## File: C:\Users\26386\Desktop\sharp_\train_slw.py

- Extension: .py
- Language: python
- Size: 4189 bytes
- Created: 2026-01-12 19:25:22
- Modified: 2026-01-16 11:29:32

### Code

```python
import torch
import torch.nn as nn
from tqdm import tqdm
from config import Config
from plot_results import save_plot


def run_slw(sharp_model, original_model, loader):
    """
    第一阶段：Single Layer Warmup (SLW)
    目标：让 Sharp 模型的 Adapter 输出尽可能接近原始模型对应层的输出。
    """
    print(f"--- Starting Stage 1: SLW (Layer-wise Alignment) ---")

    # [修复 1] 动态获取当前模型的 target layers
    model_conf = Config.get_current_model_config()
    target_layers = model_conf.get('sharp_target_layers', [])

    if not target_layers:
        print("[Warning] No target layers found for SHARP mode. Skipping SLW.")
        return

    # 准备工作
    sharp_model.train()
    original_model.eval()

    # 确保原始模型在正确的设备上
    original_model.to(Config.DEVICE)

    # 我们只训练 Adapter
    optimizer = torch.optim.Adam(sharp_model.adapters.parameters(), lr=Config.LR_SLW)
    criterion = nn.MSELoss()

    # --- Hook 机制：捕获原始模型的中间层输出 ---
    orig_feats = {}

    def get_activation(name):
        def hook(model, input, output):
            # output可能是tuple，ViT block输出通常是Tensor
            if isinstance(output, tuple):
                output = output[0]
            orig_feats[name] = output.detach()  # 必须 detach，不需要原始模型的梯度

        return hook

    # 为原始模型的每一层注册 Hook
    hooks = []

    # [修复 2] 增强对不同 ViT 实现的兼容性 (timm vs transformers)
    if hasattr(original_model, 'blocks'):
        orig_blocks = original_model.blocks
    elif hasattr(original_model, 'layers'):
        orig_blocks = original_model.layers
    elif hasattr(original_model, 'timm_model'):
        if hasattr(original_model.timm_model, 'blocks'):
            orig_blocks = original_model.timm_model.blocks
        else:
            orig_blocks = list(original_model.timm_model.children())[0]
    else:
        # Fallback for some HuggingFace structures
        orig_blocks = original_model.vit.encoder.layer

    # [修复 3] 使用动态的 target_layers 注册 Hook
    for layer_idx in target_layers:
        # 注册 Hook 到对应的 Block
        h = orig_blocks[layer_idx].register_forward_hook(get_activation(layer_idx))
        hooks.append(h)

    loss_history = []

    for epoch in range(Config.SLW_EPOCHS):
        total_loss = 0
        pbar = tqdm(loader, desc=f"SLW Epoch {epoch + 1}/{Config.SLW_EPOCHS}")

        for imgs, _ in pbar:
            imgs = imgs.to(Config.DEVICE)
            optimizer.zero_grad()
            orig_feats.clear()  # 清空上一轮的特征

            # 1. 运行原始模型 (触发 Hooks，捕获真实输出)
            with torch.no_grad():
                _ = original_model(imgs)

            # 2. 运行 SHARP 模型
            # 注意：forward 过程中，model_lib.py 里的 self.intermediate_outputs 会被填充
            _ = sharp_model(imgs)

            # 3. 计算中间层 Loss
            layer_loss = 0
            for idx in target_layers:
                if idx not in orig_feats or idx not in sharp_model.intermediate_outputs:
                    continue

                # 原始层的输出 (Ground Truth)
                y_true = orig_feats[idx]
                # SHARP Adapter 的输出 (Prediction)
                y_pred = sharp_model.intermediate_outputs[idx]

                layer_loss += criterion(y_pred, y_true)

            loss = layer_loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(slw_loss=f"{total_loss / (pbar.n + 1):.6f}")

        loss_history.append(total_loss / len(loader))

    # 训练结束后移除 Hooks
    for h in hooks:
        h.remove()

    save_plot(
        loss_history,
        f"Stage 1: {Config.EXP_MODE} SLW MSE Loss",
        f"slw_{Config.EXP_MODE}_loss",
        save_dir=Config.get_plot_path(),
        color='green'
    )
    print("SLW Stage Completed. Adapters are now aligned.")
```

