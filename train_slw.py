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