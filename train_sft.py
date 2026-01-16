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