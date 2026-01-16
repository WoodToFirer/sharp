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