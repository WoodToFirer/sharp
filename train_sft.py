import torch
import numpy as np
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from config import Config
from plot_results import save_double_axes_plot


def update_adalora_ranks(model, global_step):
    """AdaLoRA 核心：根据敏感度剪枝 Rank"""
    if "ADALORA" not in Config.EXP_MODE:
        return

    # 检查是否在剪枝时间窗口内
    if not (Config.ADALORA_T_INIT < global_step < Config.ADALORA_T_FINAL):
        return
    if global_step % Config.ADALORA_DT != 0:
        return

    # 1. 收集所有 AdaLoRA 层的敏感度
    all_sensitivity = []
    layers = []
    for module in model.modules():
        if hasattr(module, 'sensitivity') and hasattr(module, 'mask'):
            module.update_sensitivity()  # 更新移动平均
            all_sensitivity.append(module.sensitivity)
            layers.append(module)

    if not all_sensitivity: return

    # 2. 全局阈值计算
    # 将所有层的敏感度拼接，找到由于 Budget 限制需要的阈值
    concat_sens = torch.cat(all_sensitivity)
    # 计算当前需要的总参数 budget (线性衰减)
    t = global_step
    t0 = Config.ADALORA_T_INIT
    tf = Config.ADALORA_T_FINAL

    current_budget_ratio = 1.0 - (1.0 - Config.ADALORA_TARGET_RANK / Config.ADALORA_INIT_RANK) * \
                           ((t - t0) / (tf - t0))
    # 保证不低于目标
    total_ranks = concat_sens.numel()
    keep_k = int(total_ranks * current_budget_ratio)

    if keep_k >= total_ranks: return

    # 找到 Top-K 的阈值
    sorted_sens, _ = torch.sort(concat_sens, descending=True)
    threshold = sorted_sens[keep_k]

    # 3. 更新 Mask
    with torch.no_grad():
        for layer in layers:
            layer.mask.data = (layer.sensitivity >= threshold).float()


def run_sft(model, loader):
    print(f"--- Starting SFT (Mode: {Config.EXP_MODE}) ---")
    model.train()

    # 参数组
    params = []
    if Config.EXP_MODE == "FFN":
        params = list(model.parameters())
    elif Config.EXP_MODE == "BASELINE":
        params = list(model.classifier_head.parameters())
    else:
        # LoRA / SHARP / AdaLoRA
        params = list(model.adapters.parameters()) + list(model.classifier_head.parameters())

    optimizer = torch.optim.AdamW(params, lr=Config.LR_SFT)
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.SFT_EPOCHS, eta_min=1e-6)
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

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100. * correct / total:.2f}%")

        scheduler.step()
        loss_hist.append(total_loss / len(loader))
        acc_hist.append(100. * correct / total)

    # 保存
    save_double_axes_plot(loss_hist, acc_hist, "SFT Training", "sft_metrics", Config.get_plot_path())