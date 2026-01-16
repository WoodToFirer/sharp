import torch
import os
import copy
from transformers import AutoModel
from config import Config
from model_lib import SHARPViT
from dataset import get_dataloaders
from train_slw import run_slw
from train_sft import run_sft
from config import Config


def main():
    # 打印当前配置
    conf = Config.get_current_model_config()
    print(f"Current Model: {Config.MODEL_NAME}")
    print(f"Model Path: {conf['path']}")
    print(f"Experiment Mode: {Config.EXP_MODE}")

    save_path = Config.get_save_path()
    print(f"Save Dir: {save_path}")

    # 1. 加载本地权重
    base_model = AutoModel.from_pretrained(
        conf['path'],
        local_files_only=True,
        trust_remote_code=True
    ).to(Config.DEVICE)

    # 2. 原始模型副本 (仅 SHARP 模式且需要 SLW 时)
    original_model = None
    if "SHARP" in Config.EXP_MODE:
        original_model = copy.deepcopy(base_model)
        original_model.eval()
        for p in original_model.parameters(): p.requires_grad = False

    # 3. 初始化 SHARP/PEFT 模型
    sharp_model = SHARPViT(base_model).to(Config.DEVICE)

    # 4. 数据
    slw_loader, train_loader, test_loader = get_dataloaders()

    # 5. 训练流
    # SHARP 模式需要先跑 SLW
    if "SHARP" in Config.EXP_MODE:
        run_slw(sharp_model, original_model, slw_loader)
        run_sft(sharp_model, train_loader)

    # 其他模式 (LORA, ADALORA, FFN, BASELINE) 直接跑 SFT
    else:
        run_sft(sharp_model, train_loader)

    # 保存
    torch.save(sharp_model.state_dict(), os.path.join(save_path, f"{Config.EXP_MODE.lower()}_final.pth"))


if __name__ == "__main__":
    main()