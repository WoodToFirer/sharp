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

    # 优化器设置
    decay = 1e-4 if Config.EXP_MODE == "FFN" else 0.0
    optimizer = torch.optim.AdamW(params, lr=Config.LR_SFT, weight_decay=decay)

    # 学习率调度器
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.6, patience=1, min_lr=1e-7)

    criterion = torch.nn.CrossEntropyLoss()

    loss_hist, acc_hist = [], []
    global_step = 0

    # 获取正则化权重，如果 config 里没写，默认为 0.1
    orth_reg_weight = getattr(Config, 'ADALORA_ORTH_REG_WEIGHT', 0.1)

    # 初始化最佳精度记录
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

            #AdaLoRA Hook: 更新 Mask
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

    # 训练结束，保存最终状态 (用于分析过拟合)
    final_ckpt_path = os.path.join(save_dir, f"{Config.EXP_MODE.lower()}_final.pth")
    torch.save(model.state_dict(), final_ckpt_path)
    print(f"--- Training Finished. Final Accuracy: {acc_hist[-1]:.2f}% (Best: {best_acc:.2f}%) ---")
    print(f"Final model saved to {final_ckpt_path}")

    # 保存结果图表
    save_double_axes_plot(loss_hist, acc_hist, "SFT Training", "sft_metrics", Config.get_plot_path())