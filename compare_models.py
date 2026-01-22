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