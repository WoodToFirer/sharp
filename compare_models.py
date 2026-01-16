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