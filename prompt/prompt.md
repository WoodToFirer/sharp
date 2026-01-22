# Table of Contents
- C:\Users\26386\Desktop\sharp_\.gitignore
- C:\Users\26386\Desktop\sharp_\clean_checkpoints.py
- C:\Users\26386\Desktop\sharp_\compare_models.py
- C:\Users\26386\Desktop\sharp_\config.py
- C:\Users\26386\Desktop\sharp_\dataset.py
- C:\Users\26386\Desktop\sharp_\main.py
- C:\Users\26386\Desktop\sharp_\model_lib.py
- C:\Users\26386\Desktop\sharp_\plot_results.py
- C:\Users\26386\Desktop\sharp_\run_all.py
- C:\Users\26386\Desktop\sharp_\run_sharp.sh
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

## File: C:\Users\26386\Desktop\sharp_\clean_checkpoints.py

- Extension: .py
- Language: python
- Size: 1813 bytes
- Created: 2026-01-16 22:05:18
- Modified: 2026-01-16 22:05:28

### Code

```python
import torch
import os
import copy
from transformers import AutoModel
from config import Config
from model_lib import SHARPViT


def clean_checkpoint(mode):
    print(f"\n--- Cleaning Checkpoint for {mode} ---")
    Config.EXP_MODE = mode

    # 1. 构造“瘦身”后的模型结构
    conf = Config.get_current_model_config()
    base_model = AutoModel.from_pretrained(conf['path'], local_files_only=True, trust_remote_code=True)
    model = SHARPViT(base_model)  # 这里会执行硬剪枝，参数量变为 43M

    # 2. 路径配置
    save_dir = os.path.join(Config.BASE_SAVE_DIR, Config.MODEL_NAME, mode.lower())
    ckpt_path = os.path.join(save_dir, f"{mode.lower()}_final.pth")

    if not os.path.exists(ckpt_path):
        print(f"[Skip] File not found: {ckpt_path}")
        return

    # 3. 加载旧的“大”权重
    # strict=False 会自动忽略掉文件里存在但模型里没有的层（即那些被我们删掉的层）
    print(f"Loading large checkpoint: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)

    # 4. 保存新的“小”权重
    # 此时 model.state_dict() 里已经没有那些废弃层的 key 了
    new_size_mb_est = os.path.getsize(ckpt_path) / 1024 / 1024
    print(f"Original Size: ~{new_size_mb_est:.2f} MB")

    print("Saving cleaned checkpoint...")
    torch.save(model.state_dict(), ckpt_path)

    final_size_mb = os.path.getsize(ckpt_path) / 1024 / 1024
    print(f"New Size:      ~{final_size_mb:.2f} MB")
    print(f"[Success] Cleaned {mode}!")


if __name__ == "__main__":
    # 只清理 SHARP 系列的模型
    modes_to_clean = ["SHARP_LORA", "SHARP_ADALORA"]

    for m in modes_to_clean:
        clean_checkpoint(m)
```

## File: C:\Users\26386\Desktop\sharp_\compare_models.py

- Extension: .py
- Language: python
- Size: 6295 bytes
- Created: 2026-01-14 19:25:29
- Modified: 2026-01-18 16:12:59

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
    """
    精确计算 FLOPs 和 有效参数量
    由于 model_lib 已经实现了硬剪枝(Hard Pruning)，这里直接统计存在参数即可。
    """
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

    # 2. 计算参数量 (直接统计所有注册参数)
    total_params = sum(p.numel() for p in model.parameters())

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

    # 1. 确定保存路径
    output_dir = os.path.join(Config.BASE_PLOT_DIR, Config.MODEL_NAME)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Results will be saved to: {output_dir}")

    _, _, test_loader = get_dataloaders()

    print(f"Loading Base: {Config.MODEL_NAME}")
    conf = Config.get_current_model_config()

    # 每次循环都从原始模型开始，确保环境隔离
    # 注意：这里的 base_model 仅用于给 SHARPViT 做种子
    base_model = AutoModel.from_pretrained(conf['path'], local_files_only=True, trust_remote_code=True)

    results = []

    for mode in MODES:
        print(f"\n--- Evaluating {mode} ---")
        Config.EXP_MODE = mode

        # 创建模型 (如果模式是 SHARP，这里会自动执行硬剪枝)
        model = SHARPViT(copy.deepcopy(base_model))
        save_dir = os.path.join(Config.BASE_SAVE_DIR, Config.MODEL_NAME, mode.lower())
        # 读取权重
        ckpt_path = os.path.join(save_dir, f"{mode.lower()}_best.pth")
        if not os.path.exists(ckpt_path):
            # 找不到 best 就找 final
            print(f"[Info] {mode}_best.pth not found, trying final...")
            ckpt_path = os.path.join(save_dir, f"{mode.lower()}_final.pth")
        if os.path.exists(ckpt_path):
            print(f"Loading weights from {ckpt_path}")
            state_dict = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(state_dict, strict=False)
        else:
            print(f"[Warning] No checkpoint found for {mode}, using random init!")

        model.to(Config.DEVICE)
        model.eval()

        print("  -> Calculating FLOPs & Params...")

        # 1. 深拷贝一个临时模型用于 profiling
        model_profiling = copy.deepcopy(model)

        # 2. 计算
        gflops, params = calculate_flops_and_params(model_profiling, mode)

        # 3. 立即销毁副本并清理显存
        del model_profiling
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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
        print(f"  -> Acc: {acc:.4f}, Params: {params:.2f} M")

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
- Size: 2995 bytes
- Created: 2026-01-12 19:24:14
- Modified: 2026-01-20 15:40:14

### Code

```python
import os


class Config:
    # --- 基础路径配置 ---
    # 修改为你的实际数据路径
    TRAIN_DIR = "/HOME/paratera_xy/pxy1154/HDD_POOL/zhaotong/sharp_/image_after_classification/train"
    TEST_DIR = "/HOME/paratera_xy/pxy1154/HDD_POOL/zhaotong/sharp_/image_after_classification/test"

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
    DEVICE = "cuda:0"  # 逻辑 ID，实际物理 ID 由外部 CUDA_VISIBLE_DEVICES 控制

    # --- PEFT 配置 ---
    LORA_RANK = 64
    LORA_ALPHA = 128
    LORA_DROPOUT = 0.05

    # AdaLoRA 特有
    ADALORA_INIT_RANK = 96
    ADALORA_TARGET_RANK = 48
    ADALORA_BETA1 = 0.85
    ADALORA_BETA2 = 0.85
    ADALORA_T_INIT = 1000  # 预热步数
    ADALORA_T_FINAL = 3000  # 结束剪枝步数
    ADALORA_DT = 50  # 剪枝频率
    ADALORA_ORTH_REG_WEIGHT = 0.15  # 正交正则化权重

    # --- 训练超参数 ---
    SLW_EPOCHS = 100  # SHARP 专用第一阶段
    SFT_EPOCHS = 100  # 全局微调
    BATCH_SIZE = 128

    LR_SLW = 2e-3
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
- Size: 9049 bytes
- Created: 2026-01-12 19:24:50
- Modified: 2026-01-18 15:50:59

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

    def __init__(self, in_features, out_features, rank=Config.ADALORA_INIT_RANK, use_act=False):
        super().__init__()
        self.rank = rank
        self.in_features = in_features
        self.out_features = out_features
        self.use_act = use_act  # <--- 新增

        # SVD Components
        # P: [In, Rank], Q: [Rank, Out], Lambda: [Rank]
        self.lora_P = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_Q = nn.Parameter(torch.zeros(rank, out_features))
        self.rank_scale = nn.Parameter(torch.randn(rank) * 0.01 + 1.0)  # Lambda (Singular Values)

        self.scaling = Config.LORA_ALPHA / rank

        # Sensitivity Tracking (不参与梯度更新)
        self.register_buffer('sensitivity', torch.zeros(rank))
        self.register_buffer('mask', torch.ones(rank))  # 1 表示保留，0 表示剪枝

        if self.use_act:
            self.act = nn.GELU()

    def forward(self, x):
        # x: [..., In]
        # masked_lambda = Lambda * Mask
        effective_lambda = self.rank_scale * self.mask

        # W_delta = P @ diag(Lambda) @ Q
        # 优化计算顺序: x @ P -> * Lambda -> @ Q
        x_mapped = x @ self.lora_P
        x_scaled = x_mapped * effective_lambda.view(1, 1, -1)  # Broadcasting
        if self.use_act:
            x_scaled = self.act(x_scaled)
        delta = x_scaled @ self.lora_Q

        return delta * self.scaling

    def get_ortho_loss(self):
        # 目标: ||P^T P - I|| + ||Q Q^T - I||
        # P: [In, Rank], Q: [Rank, Out]

        # 1. 计算 P 的正交误差
        p_prod = torch.mm(self.lora_P.t(), self.lora_P)
        p_eye = torch.eye(self.rank, device=p_prod.device)
        p_loss = torch.norm(p_prod - p_eye, p='fro')

        # 2. 计算 Q 的正交误差
        q_prod = torch.mm(self.lora_Q, self.lora_Q.t())
        q_eye = torch.eye(self.rank, device=q_prod.device)
        q_loss = torch.norm(q_prod - q_eye, p='fro')

        return 0.5 * (p_loss + q_loss)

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

    def __init__(self, in_features, out_features, rank=Config.LORA_RANK,use_act=False):
        super().__init__()
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        self.scaling = Config.LORA_ALPHA / rank

        self.use_act = use_act  # <--- 新增
        if self.use_act:
            self.act = nn.GELU()

    def forward(self, x):
        if self.use_act:
            return (self.act(x @ self.lora_A) @ self.lora_B) * self.scaling
        else:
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

        # 保存引用以便后续操作
        self.blocks = blocks

        # 逻辑分支
        if "SHARP" in mode:
            # SHARP 模式：跳过某些层，用 Adapter 替代
            # Adapter 插入在 target_layers 的位置
            for i in self.target_layers:
                layer_id = str(i)

                # --- [新增的关键修改: 硬剪枝] ---
                # 将原本的 Transformer Block 替换为恒等映射(空壳)
                # 这样既释放了显存，保存模型时也不会保存该层的参数
                self.blocks[i] = nn.Identity()
                # -------------------------------

                if "ADALORA" in mode:
                    self.adapters[layer_id] = AdaLoRALayer(self.embed_dim, self.embed_dim, use_act=True)
                else:
                    self.adapters[layer_id] = LoRALayer(self.embed_dim, self.embed_dim, use_act=True)

        elif mode in ["LORA", "ADALORA"]:
            # 标准 PEFT 模式：所有层都保留，Adapter 并联
            for i in range(len(self.blocks)):
                if mode == "ADALORA":
                    self.adapters[str(i)] = AdaLoRALayer(self.embed_dim, self.embed_dim,use_act=False)
                else:
                    self.adapters[str(i)] = LoRALayer(self.embed_dim, self.embed_dim,use_act=False)

    def get_adalora_ortho_loss(self):
        total_ortho_loss = 0.0
        count = 0
        for name, module in self.adapters.items():
            if isinstance(module, AdaLoRALayer):
                total_ortho_loss += module.get_ortho_loss()
                count += 1
        return total_ortho_loss

    def forward(self, x):
        # Embedding
        m = self.internal
        x = m.patch_embed(x)
        x = m._pos_embed(x)
        if hasattr(m, 'patch_drop'): x = m.patch_drop(x)

        self.intermediate_outputs = {}  # 清空 Cache

        # 重新获取 blocks 引用，确保使用的是被修改后的列表
        if hasattr(self.internal, 'blocks'):
            blocks = self.internal.blocks
        elif hasattr(self.internal, 'layers'):
            blocks = self.internal.layers
        else:
            blocks = list(self.internal.children())[0]

        for i, block in enumerate(blocks):
            layer_id = str(i)

            # --- 分支逻辑 ---
            if "SHARP" in Config.EXP_MODE:
                if i in self.target_layers:
                    # SHARP: Block 已经被替换为 Identity，所以 block(x) 等于 x (无操作)
                    # 我们直接计算 Adapter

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
- Size: 2407 bytes
- Created: 2026-01-16 16:20:35
- Modified: 2026-01-17 16:44:13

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
    "BASELINE",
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

## File: C:\Users\26386\Desktop\sharp_\run_sharp.sh

- Extension: .sh
- Language: bash
- Size: 354 bytes
- Created: 2026-01-20 15:25:23
- Modified: 2026-01-20 16:11:18

### Code

```bash
#!/bin/bash
#SBATCH --job-name=sharp_train
#SBATCH -p ai
#SBATCH -N 1
#SBATCH -G 1
#SBATCH --cpus-per-task=12

## 1. 加载 Conda 环境
source /HOME/paratera_xy/pxy1154/miniconda3/etc/profile.d/conda.sh
conda activate sharp

## 2. 切换到项目目录
cd /HOME/paratera_xy/pxy1154/HDD_POOL/zhaotong/sharp_/

## 3. 运行 Python 程序
python run_all.py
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
- Size: 5871 bytes
- Created: 2026-01-12 19:25:32
- Modified: 2026-01-18 21:43:05

### Code

```python
import torch
import os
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
        # 注意：需要确保 model_lib.py 里的 AdaLoRALayer 定义了 sensitivity 和 mask
        if hasattr(module, 'sensitivity') and hasattr(module, 'mask'):
            module.update_sensitivity()
            all_sensitivity.append(module.sensitivity)
            layers.append(module)

    if not all_sensitivity: return

    concat_sens = torch.cat(all_sensitivity)
    t = global_step
    t0 = Config.ADALORA_T_INIT
    tf = Config.ADALORA_T_FINAL

    # 计算当前的 budget (剩余参数比例)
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
        # 确保这里包含 adapters 和 head 的参数
        params = list(model.adapters.parameters()) + list(model.classifier_head.parameters())

    # --- [优化器设置] ---
    decay = 1e-4 if Config.EXP_MODE == "FFN" else 0.0
    optimizer = torch.optim.AdamW(params, lr=Config.LR_SFT, weight_decay=decay)

    # 学习率调度器
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.6, patience=1, min_lr=1e-7)

    criterion = torch.nn.CrossEntropyLoss()

    loss_hist, acc_hist = [], []
    global_step = 0

    # 获取正则化权重，如果 config 里没写，默认为 0.1
    orth_reg_weight = getattr(Config, 'ADALORA_ORTH_REG_WEIGHT', 0.1)

    # --- [新增] 初始化最佳精度记录 ---
    best_acc = 0.0
    save_dir = Config.get_save_path()

    for epoch in range(Config.SFT_EPOCHS):
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{Config.SFT_EPOCHS}")
        total_loss, correct, total = 0, 0, 0

        for imgs, labels in pbar:
            imgs, labels = imgs.to(Config.DEVICE), labels.to(Config.DEVICE)
            global_step += 1

            optimizer.zero_grad()
            outputs = model(imgs)
            if isinstance(outputs, dict): outputs = outputs['logits']

            # 1. 基础分类 Loss
            cls_loss = criterion(outputs, labels)

            # 2. AdaLoRA 正交正则化 Loss
            ortho_loss = 0.0
            if "ADALORA" in Config.EXP_MODE:
                if hasattr(model, 'get_adalora_ortho_loss'):
                    ortho_loss = model.get_adalora_ortho_loss() * orth_reg_weight
                else:
                    ortho_loss = 0.0

            # 总 Loss
            loss = cls_loss + ortho_loss

            loss.backward()

            # --- AdaLoRA Hook: 更新 Mask ---
            update_adalora_ranks(model, global_step)

            optimizer.step()

            total_loss += loss.item()
            _, preds = outputs.max(1)
            total += labels.size(0)
            correct += preds.eq(labels).sum().item()

            current_lr = optimizer.param_groups[0]['lr']

            # 格式化显示
            loss_val = cls_loss.item()
            ort_val = ortho_loss.item() if isinstance(ortho_loss, torch.Tensor) else ortho_loss

            pbar.set_postfix(
                cls=f"{loss_val:.3f}",
                ort=f"{ort_val:.3f}",
                acc=f"{100. * correct / total:.2f}%",
                lr=f"{current_lr:.2e}"
            )

        # 计算本 Epoch 平均 Loss
        epoch_avg_loss = total_loss / len(loader)
        epoch_acc = 100. * correct / total

        scheduler.step(epoch_avg_loss)

        loss_hist.append(epoch_avg_loss)
        acc_hist.append(epoch_acc)

        # 如果当前 Epoch 的测试精度超过了历史最佳，保存为 _best.pth
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            best_ckpt_path = os.path.join(save_dir, f"{Config.EXP_MODE.lower()}_best.pth")
            torch.save(model.state_dict(), best_ckpt_path)
            # 在控制台打印高亮提示
            print(f"  ★ [Epoch {epoch+1}] New Best Accuracy: {best_acc:.2f}%! Saved to {best_ckpt_path}")

    # --- Save Final Model ---
    # 训练结束，保存最终状态 (用于分析过拟合)
    final_ckpt_path = os.path.join(save_dir, f"{Config.EXP_MODE.lower()}_final.pth")
    torch.save(model.state_dict(), final_ckpt_path)
    print(f"--- Training Finished. Final Accuracy: {acc_hist[-1]:.2f}% (Best: {best_acc:.2f}%) ---")
    print(f"Final model saved to {final_ckpt_path}")

    # 保存结果图表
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

