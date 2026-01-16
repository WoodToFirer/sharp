import matplotlib.pyplot as plt
import pandas as pd
import os


def save_plot(history, title, filename, save_dir="./outputs", color='blue'):
    """第一阶段 SLW 使用：仅记录 Loss"""
    os.makedirs(save_dir, exist_ok=True)
    epochs = list(range(1, len(history) + 1))

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history, marker='o', color=color, label='Loss')
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.grid(True)
    plt.legend()

    plt.savefig(os.path.join(save_dir, f"{filename}.png"))
    plt.close()

    # 保存数据到 Excel
    df = pd.DataFrame({'Epoch': epochs, 'Loss': history})
    df.to_excel(os.path.join(save_dir, f"{filename}.xlsx"), index=False)


def save_double_axes_plot(loss_history, acc_history, title, filename, save_dir="./outputs"):
    """第二阶段 SFT 使用：同时记录 Loss (左轴) 和 Accuracy (右轴)"""
    os.makedirs(save_dir, exist_ok=True)
    epochs = list(range(1, len(loss_history) + 1))

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # 绘制 Loss 曲线 (左轴)
    color_loss = 'tab:red'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color=color_loss)
    ax1.plot(epochs, loss_history, color=color_loss, marker='o', label='Train Loss')
    ax1.tick_params(axis='y', labelcolor=color_loss)

    # 创建共用 x 轴的右轴绘制 Accuracy
    ax2 = ax1.twinx()
    color_acc = 'tab:blue'
    ax2.set_ylabel('Accuracy (%)', color=color_acc)
    ax2.plot(epochs, acc_history, color=color_acc, marker='s', label='Test Accuracy')
    ax2.tick_params(axis='y', labelcolor=color_acc)

    plt.title(title)
    fig.tight_layout()

    plt.savefig(os.path.join(save_dir, f"{filename}.png"))
    plt.close()

    # 保存数据到 Excel
    df = pd.DataFrame({
        'Epoch': epochs,
        'Loss': loss_history,
        'Accuracy': acc_history
    })
    df.to_excel(os.path.join(save_dir, f"{filename}.xlsx"), index=False)