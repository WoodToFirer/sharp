import torch
import gc
import time
import sys
from config import Config
from main import main

# 定义你想要运行的所有模式
# 注意：顺序可以根据需要调整，建议先跑简单的，再跑复杂的
MODES_TO_RUN = [
    # "BASELINE",
    "LORA",
    "ADALORA",
    "SHARP_LORA",
    "SHARP_ADALORA",
    "FFN"
]


def clean_memory():
    """强制清理显存和垃圾回收"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()


def run_pipeline():
    total_start_time = time.time()
    success_modes = []
    failed_modes = []

    print(f"   Automated Training Pipeline")
    print(f"   Target Device: {Config.DEVICE}")
    print(f"   Modes to run: {MODES_TO_RUN}")

    for mode in MODES_TO_RUN:
        mode_start_time = time.time()
        print(f"\n>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        print(f"   [START] Training Mode: {mode}")
        print(f"<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")

        try:
            # 1. 动态修改全局配置
            Config.EXP_MODE = mode

            # 2. 清理之前的显存残留
            clean_memory()

            # 3. 运行主程序
            # 注意：main() 里面已经包含了保存逻辑，不需要额外处理
            main()

            success_modes.append(mode)
            print(f"\n[SUCCESS] Mode {mode} finished.")

        except Exception as e:
            print(f"\n[ERROR] Mode {mode} failed with error:")
            print(e)
            import traceback
            traceback.print_exc()
            failed_modes.append(mode)

        finally:
            # 4. 再次清理显存，确保下一个模式有干净的环境
            clean_memory()

            elapsed = time.time() - mode_start_time
            print(f"[INFO] Time elapsed for {mode}: {elapsed / 60:.2f} mins")
            print("---------------------------------------------------\n")

    # --- 最终总结 ---
    total_time = time.time() - total_start_time
    print(f"   Pipeline Completed in {total_time / 3600:.2f} hours")
    print(f"   Successful Modes: {success_modes}")
    print(f"   Failed Modes:     {failed_modes}")


if __name__ == "__main__":
    # 确保 Python 路径包含当前目录
    sys.path.append(".")
    run_pipeline()