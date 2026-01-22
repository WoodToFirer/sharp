import torch
import os
import copy
from transformers import AutoModel
from config import Config
from model_lib import SHARPViT


def clean_checkpoint(mode):
    print(f"\n--- Cleaning Checkpoint for {mode} ---")
    Config.EXP_MODE = mode

    # 1. 构造“瘦身”后的模型结构
    conf = Config.get_current_model_config()
    base_model = AutoModel.from_pretrained(conf['path'], local_files_only=True, trust_remote_code=True)
    model = SHARPViT(base_model)  # 这里会执行硬剪枝，参数量变为 43M

    # 2. 路径配置
    save_dir = os.path.join(Config.BASE_SAVE_DIR, Config.MODEL_NAME, mode.lower())
    ckpt_path = os.path.join(save_dir, f"{mode.lower()}_final.pth")

    if not os.path.exists(ckpt_path):
        print(f"[Skip] File not found: {ckpt_path}")
        return

    # 3. 加载旧的“大”权重
    print(f"Loading large checkpoint: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)

    # 4. 保存新的“小”权重
    new_size_mb_est = os.path.getsize(ckpt_path) / 1024 / 1024
    print(f"Original Size: ~{new_size_mb_est:.2f} MB")

    print("Saving cleaned checkpoint...")
    torch.save(model.state_dict(), ckpt_path)

    final_size_mb = os.path.getsize(ckpt_path) / 1024 / 1024
    print(f"New Size:      ~{final_size_mb:.2f} MB")
    print(f"[Success] Cleaned {mode}!")


if __name__ == "__main__":
    # 只清理 SHARP 系列的模型
    modes_to_clean = ["SHARP_LORA", "SHARP_ADALORA"]

    for m in modes_to_clean:
        clean_checkpoint(m)