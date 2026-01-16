# Table of Contents
- C:\Users\26386\Desktop\sharp_\compare_models.py
- C:\Users\26386\Desktop\sharp_\config.py
- C:\Users\26386\Desktop\sharp_\dataset.py
- C:\Users\26386\Desktop\sharp_\main.py
- C:\Users\26386\Desktop\sharp_\model_lib.py
- C:\Users\26386\Desktop\sharp_\plot_results.py
- C:\Users\26386\Desktop\sharp_\split_dataset.py
- C:\Users\26386\Desktop\sharp_\train_sft.py
- C:\Users\26386\Desktop\sharp_\train_slw.py

## File: C:\Users\26386\Desktop\sharp_\compare_models.py

- Extension: .py
- Language: python
- Size: 7519 bytes
- Created: 2026-01-14 19:25:29
- Modified: 2026-01-15 21:37:54

### Code

```python
import torch
import torch.nn as nn
import os
import copy
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, recall_score
from tqdm import tqdm
from transformers import AutoModel
import thop

# 导入您的项目模块
from config import Config
from model_lib import SHARPViT
from dataset import get_dataloaders

font_path = './prompt/msyh.ttf'
MODES = ["BASELINE", "SHARP_LORA", "SHARP_ADALORA", "FFN"]
SAVE_DIR = "./outputs"


def count_effective_parameters(model, mode):
    """
    计算模型的有效推理参数量 (Effective Inference Parameters)
    """
    # 1. 计算物理总参数量
    total_params = sum(p.numel() for p in model.parameters())

    # 2. 如果是 Baseline/FFN，直接返回
    if mode in ["BASELINE", "FFN"]:
        return total_params / 1e6

    # 3. 如果是 SHARP 模式，扣除被跳过层的参数
    skipped_params = 0
    if hasattr(model.internal, 'blocks'):
        blocks = model.internal.blocks
    elif hasattr(model.internal, 'layers'):
        blocks = model.internal.layers
    else:
        blocks = list(model.internal.children())[0]

    targets = Config.TARGET_LAYERS
    print(f"  [Info] Calculating effective params for {mode}. Skipping layers: {targets}")

    for i, block in enumerate(blocks):
        if i in targets:
            block_p = sum(p.numel() for p in block.parameters())
            skipped_params += block_p

    effective_params = total_params - skipped_params
    return effective_params / 1e6


def calculate_flops(model, input_size=(1, 3, 224, 224)):
    """
    [修改] 计算模型的 FLOPs (GFLOPs)
    原理：使用 thop 追踪 forward 过程。
    由于 SHARPViT 的 forward 中包含 if i in TARGET_LAYERS 的逻辑，
    thop 会自动只计算实际执行的算子（即跳过的层不会被计入）。
    """
    model.eval()
    device = next(model.parameters()).device
    dummy_input = torch.randn(*input_size).to(device)

    print("  -> Calculating FLOPs with thop...")

    # thop.profile 返回的是 MACs (Multiply-Accumulate Operations)
    # 通常 1 MAC ≈ 2 FLOPs
    macs, params = thop.profile(model, inputs=(dummy_input,), verbose=False)

    flops = 2 * macs
    gflops = flops / 1e9  # 转换为 GFLOPs

    return gflops


def load_model_for_mode(mode, base_model):
    """根据模式动态加载模型"""
    print(f"\n[+] Loading model for mode: {mode}...")
    Config.EXP_MODE = mode
    model = SHARPViT(copy.deepcopy(base_model))

    ckpt_path = f"./checkpoints/{mode.lower()}/{mode.lower()}_final.pth"
    if os.path.exists(ckpt_path):
        print(f"  -> Loading weights from {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location=Config.DEVICE)
        model.load_state_dict(state_dict)
    else:
        print(f"  [!] Warning: Checkpoint not found at {ckpt_path}. Using random initialization!")

    model.to(Config.DEVICE)
    model.eval()
    return model


def evaluate_performance(model, loader):
    """在测试集上评估性能"""
    y_true = []
    y_pred = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="  -> Evaluating"):
            imgs = imgs.to(Config.DEVICE)
            outputs = model(imgs)

            if isinstance(outputs, dict):
                outputs = outputs['logits']

            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    return y_true, y_pred


def plot_confusion_matrix(y_true, y_pred, mode, save_dir, class_names):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {mode}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"cm_{mode.lower()}.png"))
    plt.close()


def main():
    # [关键修改 1] 强制设定当前进程使用的 GPU，防止触碰 cuda:0
    if torch.cuda.is_available():
        torch.cuda.set_device(Config.DEVICE)
        print(f"[System] Active GPU set to: {torch.cuda.current_device()}")

    os.makedirs(SAVE_DIR, exist_ok=True)

    # 1. 准备数据
    print("--- Preparing Data ---")
    _, _, test_loader = get_dataloaders()
    class_names = test_loader.dataset.classes
    print(f"Detected Classes: {class_names}")

    # 2. 加载基础 DINOv3 (只加载一次)
    print("--- Loading Base DINOv3 Weights ---")
    local_model_path = "./weights/dinov3_vitb16"
    try:
        base_model = AutoModel.from_pretrained(
            local_model_path, local_files_only=True, trust_remote_code=True
        )
    except Exception as e:
        print(f"Error loading base model: {e}")
        return

    results = []

    # 3. 循环评测每个模型
    for mode in MODES:
        model = load_model_for_mode(mode, base_model)

        # 计算有效参数量
        params_m = count_effective_parameters(model, mode)

        # [关键修改 2] 计算 FLOPs 替代 FPS
        gflops = calculate_flops(model, input_size=(1, 3, 224, 224))

        y_true, y_pred = evaluate_performance(model, test_loader)

        acc = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro')
        f1_weighted = f1_score(y_true, y_pred, average='weighted')
        recall_macro = recall_score(y_true, y_pred, average='macro')

        res = {
            "Model": mode,
            "Accuracy": acc * 100,
            "F1-Macro": f1_macro,
            "F1-Weighted": f1_weighted,
            "Sensitivity (Recall)": recall_macro,
            "Params (M)": params_m,
            "GFLOPs": gflops  # 更新字段名
        }
        results.append(res)

        plot_confusion_matrix(y_true, y_pred, mode, SAVE_DIR, class_names)

        report = classification_report(y_true, y_pred, target_names=class_names)
        with open(os.path.join(SAVE_DIR, f"report_{mode.lower()}.txt"), "w") as f:
            f.write(report)

        print(f"  -> {mode} Results: Acc={acc:.4f}, GFLOPs={gflops:.2f}, Effective Params={params_m:.2f}M")

    df = pd.DataFrame(results)
    excel_path = os.path.join(SAVE_DIR, "final_comparison_metrics.xlsx")
    df.to_excel(excel_path, index=False)
    print(f"\n[+] All quantitative results saved to {excel_path}")
    print(df)

    # 绘制对比图 [更新]
    metrics_to_plot = ["Accuracy", "Params (M)", "GFLOPs"]  # 更新绘图列表
    plt.figure(figsize=(15, 5))
    for i, metric in enumerate(metrics_to_plot):
        plt.subplot(1, 3, i + 1)
        sns.barplot(x="Model", y=metric, data=df, hue="Model", palette="viridis", legend=False)
        plt.title(f"Comparison of {metric}")
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        for index, row in df.iterrows():
            plt.text(index, row[metric], f'{row[metric]:.2f}', color='black', ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "comparison_charts.png"))
    print("[+] Comparison charts saved.")


if __name__ == "__main__":
    main()
```

## File: C:\Users\26386\Desktop\sharp_\config.py

- Extension: .py
- Language: python
- Size: 1361 bytes
- Created: 2026-01-12 19:24:14
- Modified: 2026-01-15 16:42:34

### Code

```python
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
```

## File: C:\Users\26386\Desktop\sharp_\dataset.py

- Extension: .py
- Language: python
- Size: 3128 bytes
- Created: 2026-01-12 19:25:03
- Modified: 2026-01-15 11:21:10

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
        num_workers=16
    )

    return slw_loader, train_loader, test_loader
```

## File: C:\Users\26386\Desktop\sharp_\main.py

- Extension: .py
- Language: python
- Size: 2652 bytes
- Created: 2026-01-12 17:50:06
- Modified: 2026-01-15 15:23:12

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

def main():
    # 0. 检查保存目录
    os.makedirs(Config.SAVE_DIR, exist_ok=True)

    # 1. 加载本地 DINOv3 权重 [cite: 178]
    print(f"Loading {Config.MODEL_NAME} from local storage...")
    local_model_path = "./weights/dinov3_vitb16"

    try:
        base_model = AutoModel.from_pretrained(
            local_model_path,
            local_files_only=True,
            trust_remote_code=True
        ).to(Config.DEVICE)
    except Exception as e:
        print(f"Model Load Failed: {e}")
        return

    # 2. 准备原始模型副本（仅在非 Baseline 时用于对齐）[cite: 199, 201]
    original_model = None
    if Config.EXP_MODE != "BASELINE":
        original_model = copy.deepcopy(base_model)
        original_model.eval()
        for param in original_model.parameters():
            param.requires_grad = False

    # 3. 初始化 SHARP 包装模型
    sharp_model = SHARPViT(base_model).to(Config.DEVICE)

    # 4. 加载数据
    slw_loader, train_loader, test_loader = get_dataloaders()

    # 5. 执行训练流程 [cite: 92]
    is_sharp_mode = Config.EXP_MODE in ["SHARP_LORA", "SHARP_ADALORA"]

    if is_sharp_mode:
        # 第一阶段：SLW (输出对齐)
        # 必须确保 original_model 已加载
        if original_model is None:
            # 为了安全，这里再做一次防御性加载（通常上面已经加载了）
            original_model = copy.deepcopy(base_model)
            original_model.eval()

        run_slw(sharp_model, original_model, slw_loader)
        # 第二阶段：SFT
        run_sft(sharp_model, train_loader)

    elif Config.EXP_MODE == "FFN":
        # [新增] FFN 模式直接进 SFT，不需要 SLW
        print("Running FFN: Full Parameter Fine-Tuning.")
        run_sft(sharp_model, train_loader)

    else:
        # BASELINE 模式
        print("Running Baseline: Head Training Only.")
        run_sft(sharp_model, train_loader)

    current_dir = Config.get_save_path()
    save_filename = f"{Config.EXP_MODE.lower()}_final.pth"
    save_path = os.path.join(current_dir, save_filename)

    torch.save(sharp_model.state_dict(), save_path)
    print(f"训练结束。模式: {Config.EXP_MODE}")
    print(f"模型已保存至: {save_path}")
    print(f"图表和数据已保存至: {Config.get_plot_path()}")

if __name__ == "__main__":
    main()
```

## File: C:\Users\26386\Desktop\sharp_\model_lib.py

- Extension: .py
- Language: python
- Size: 4778 bytes
- Created: 2026-01-12 19:24:50
- Modified: 2026-01-15 15:18:51

### Code

```python
import torch
import torch.nn as nn
from config import Config


class SHARPAdaLoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=Config.LORA_RANK):
        super().__init__()
        # 这里的 Adapter 充当残差修正的角色
        # 目标：Output_Target ≈ Input + Adapter(Input)
        # 这模拟了 Transformer Block 的残差结构：x + Attn(x) + MLP(x)

        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))  # 初始化为0，保证初始状态接近恒等映射
        self.scaling = 1.0

        if Config.EXP_MODE == "SHARP_ADALORA":
            self.rank_scale = nn.Parameter(torch.ones(rank))
        else:
            self.register_buffer('rank_scale', torch.ones(rank))

    def forward(self, x):
        # x: [Batch, Tokens, Dim]
        # Low-Rank path
        dropped_rank = self.rank_scale * self.lora_A
        delta = (x @ dropped_rank) @ self.lora_B

        # 原始 SHARP 论文是用参考层的参数+Delta。
        # 为了在 PyTorch 中获得实际加速，我们用 "Identity + Adapter" 来近似 "Block"。
        # 即：假设这一层没发生剧烈变化，只通过 Adapter 做非线性变换。
        return x + delta * self.scaling


class SHARPViT(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.model = base_model
        self.internal = getattr(self.model, 'timm_model', self.model)

        # 1. 冻结所有权重
        print(f"[Model] Initializing mode: {Config.EXP_MODE}")
        for param in self.model.parameters():
            if Config.EXP_MODE == "FFN":
                param.requires_grad = True  # FFN 全量微调，需要梯度
            else:
                param.requires_grad = False  # SHARP 或 BASELINE 冻结骨干

        # 2. 替换分类头
        self.classifier_head = None
        head_attr = None
        for attr in ['head', 'fc', 'classifier']:
            if hasattr(self.internal, attr):
                head_attr = attr
                break

        if head_attr:
            old_layer = getattr(self.internal, head_attr)
            in_features = old_layer.in_features if isinstance(old_layer, nn.Linear) else Config.FEATURE_DIM
            new_head = nn.Linear(in_features, Config.NUM_CLASSES)
            setattr(self.internal, head_attr, new_head)
            self.classifier_head = new_head

        # 3. 初始化 SHARP 适配器
        self.adapters = nn.ModuleDict()
        self.intermediate_outputs = {}  # 用于 SLW 训练时存储中间层输出

        if Config.EXP_MODE not in ["BASELINE", "FFN"]:
            print(f"[SHARP] Initializing Adapters for layers: {Config.TARGET_LAYERS}")
            for t_idx in Config.TARGET_LAYERS:
                dim = Config.FEATURE_DIM
                self.adapters[str(t_idx)] = SHARPAdaLoRALayer(dim, dim)

        # 获取 blocks
        if hasattr(self.internal, 'blocks'):
            self.blocks = self.internal.blocks
        elif hasattr(self.internal, 'layers'):
            self.blocks = self.internal.layers
        else:
            self.blocks = list(self.internal.children())[0]

    def _forward_features_internal(self, x):
        """核心前向传播逻辑"""
        m = self.internal
        x = m.patch_embed(x)
        x = m._pos_embed(x)
        if hasattr(m, 'patch_drop'): x = m.patch_drop(x)
        if hasattr(m, 'norm_pre'): x = m.norm_pre(x)

        # 清空 hook 缓存
        self.intermediate_outputs = {}

        for i, block in enumerate(self.blocks):
            if Config.EXP_MODE not in ["BASELINE", "FFN"] and i in Config.TARGET_LAYERS:
                x = self.adapters[str(i)](x)
            else:
                x = block(x)

            if Config.EXP_MODE not in ["BASELINE", "FFN"] and i in Config.TARGET_LAYERS:
                self.intermediate_outputs[i] = x

        x = m.norm(x)
        return x

    def forward_features(self, x):
        x = self._forward_features_internal(x)
        m = self.internal
        if hasattr(m, 'forward_head'):
            return m.forward_head(x, pre_logits=True)
        return x[:, 0]

    def forward(self, x):
        x = self._forward_features_internal(x)
        m = self.internal

        # Pooler
        if hasattr(m, 'forward_head'):
            # timm 模型的标准接口
            return m.forward_head(x)
        else:
            # 手动 Head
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
- Size: 3307 bytes
- Created: 2026-01-12 19:25:32
- Modified: 2026-01-15 15:20:42

### Code

```python
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR  # [新增] 导入调度器
from tqdm import tqdm
from config import Config
from plot_results import save_double_axes_plot


def get_tensor_output(output_obj):
    if torch.is_tensor(output_obj): return output_obj
    for attr in ['logits', 'pooler_output']:
        val = getattr(output_obj, attr, None)
        if val is not None: return val
    if isinstance(output_obj, dict): return output_obj.get('logits')
    return output_obj


def run_sft(sharp_model, loader):
    print(f"--- Starting Stage 2: SFT Phase (Mode: {Config.EXP_MODE}) ---")
    sharp_model.train()

    # 确定需要更新的参数
    if Config.EXP_MODE == "BASELINE":
        params_to_update = list(sharp_model.classifier_head.parameters())

    elif Config.EXP_MODE == "FFN":
        print("  -> FFN Mode detected: Unfreezing all parameters.")
        params_to_update = list(sharp_model.parameters())

    else:
        params_to_update = list(sharp_model.adapters.parameters()) + \
                           list(sharp_model.classifier_head.parameters())

    print(f"Params to update: {len(params_to_update)} groups.")
    if len(params_to_update) == 0:
        raise ValueError("严重错误：没有找到可训练的参数！请检查 model_lib.py 中的 head 替换逻辑。")

    # [修改] 定义优化器
    optimizer = torch.optim.AdamW(params_to_update, lr=Config.LR_SFT)

    # [新增] 定义学习率调度器：余弦退火
    # T_max=Config.SFT_EPOCHS 表示在整个训练周期内将 LR 从初始值降到 eta_min
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.SFT_EPOCHS, eta_min=1e-6)

    criterion = torch.nn.CrossEntropyLoss()

    loss_history = []
    acc_history = []

    for epoch in range(Config.SFT_EPOCHS):
        pbar = tqdm(loader, desc=f"SFT Epoch {epoch + 1}/{Config.SFT_EPOCHS}")
        correct, total, total_loss = 0, 0, 0

        # 获取当前学习率用于显示
        current_lr = scheduler.get_last_lr()[0]

        for imgs, labels in pbar:
            imgs, labels = imgs.to(Config.DEVICE), labels.to(Config.DEVICE)
            optimizer.zero_grad()

            raw_outputs = sharp_model(imgs)
            outputs = get_tensor_output(raw_outputs)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # [修改] 在进度条中显示当前 LR，方便观察衰减情况
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{100. * correct / total:.2f}%",
                lr=f"{current_lr:.2e}"
            )

        # [新增] 每个 Epoch 结束后更新学习率
        scheduler.step()

        loss_history.append(total_loss / len(loader))
        acc_history.append(100. * correct / total)

    save_double_axes_plot(
        loss_history,
        acc_history,
        f"Stage 2: {Config.EXP_MODE} SFT Training Metrics",
        f"sft_{Config.EXP_MODE}_loss_and_accuracy",
        save_dir=Config.get_plot_path()
    )
```

## File: C:\Users\26386\Desktop\sharp_\train_slw.py

- Extension: .py
- Language: python
- Size: 3067 bytes
- Created: 2026-01-12 19:25:22
- Modified: 2026-01-15 10:11:37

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

    # 准备工作
    sharp_model.train()
    original_model.eval()

    # 我们只训练 Adapter
    optimizer = torch.optim.Adam(sharp_model.adapters.parameters(), lr=Config.LR_SLW)
    criterion = nn.MSELoss()

    # --- Hook 机制：捕获原始模型的中间层输出 ---
    orig_feats = {}

    def get_activation(name):
        def hook(model, input, output):
            orig_feats[name] = output.detach()  # 必须 detach，不需要原始模型的梯度

        return hook

    # 为原始模型的每一层注册 Hook
    hooks = []
    # 假设 original_model 也是 timm ViT，结构需要一致
    orig_blocks = getattr(original_model, 'blocks', None)
    if not orig_blocks:
        orig_blocks = getattr(original_model.timm_model, 'blocks')

    for layer_idx in Config.TARGET_LAYERS:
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
            for idx in Config.TARGET_LAYERS:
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

