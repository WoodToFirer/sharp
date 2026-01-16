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