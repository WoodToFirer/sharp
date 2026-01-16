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