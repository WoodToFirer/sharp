import torch
import torch.nn as nn
from config import Config


class SHARPAdaLoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=Config.LORA_RANK):
        super().__init__()
        # 这里的 Adapter 充当残差修正的角色
        # 目标：Output_Target ≈ Input + Adapter(Input)
        # 这模拟了 Transformer Block 的残差结构：x + Attn(x) + MLP(x)

        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))  # 初始化为0，保证初始状态接近恒等映射
        self.scaling = 1.0

        if Config.EXP_MODE == "SHARP_ADALORA":
            self.rank_scale = nn.Parameter(torch.ones(rank))
        else:
            self.register_buffer('rank_scale', torch.ones(rank))

    def forward(self, x):
        # x: [Batch, Tokens, Dim]
        # Low-Rank path
        dropped_rank = self.rank_scale * self.lora_A
        delta = (x @ dropped_rank) @ self.lora_B

        # 原始 SHARP 论文是用参考层的参数+Delta。
        # 为了在 PyTorch 中获得实际加速，我们用 "Identity + Adapter" 来近似 "Block"。
        # 即：假设这一层没发生剧烈变化，只通过 Adapter 做非线性变换。
        return x + delta * self.scaling


class SHARPViT(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.model = base_model
        self.internal = getattr(self.model, 'timm_model', self.model)

        # 1. 冻结所有权重
        print(f"[Model] Initializing mode: {Config.EXP_MODE}")
        for param in self.model.parameters():
            if Config.EXP_MODE == "FFN":
                param.requires_grad = True  # FFN 全量微调，需要梯度
            else:
                param.requires_grad = False  # SHARP 或 BASELINE 冻结骨干

        # 2. 替换分类头
        self.classifier_head = None
        head_attr = None
        for attr in ['head', 'fc', 'classifier']:
            if hasattr(self.internal, attr):
                head_attr = attr
                break

        if head_attr:
            old_layer = getattr(self.internal, head_attr)
            in_features = old_layer.in_features if isinstance(old_layer, nn.Linear) else Config.FEATURE_DIM
            new_head = nn.Linear(in_features, Config.NUM_CLASSES)
            setattr(self.internal, head_attr, new_head)
            self.classifier_head = new_head

        # 3. 初始化 SHARP 适配器
        self.adapters = nn.ModuleDict()
        self.intermediate_outputs = {}  # 用于 SLW 训练时存储中间层输出

        if Config.EXP_MODE not in ["BASELINE", "FFN"]:
            print(f"[SHARP] Initializing Adapters for layers: {Config.TARGET_LAYERS}")
            for t_idx in Config.TARGET_LAYERS:
                dim = Config.FEATURE_DIM
                self.adapters[str(t_idx)] = SHARPAdaLoRALayer(dim, dim)

        # 获取 blocks
        if hasattr(self.internal, 'blocks'):
            self.blocks = self.internal.blocks
        elif hasattr(self.internal, 'layers'):
            self.blocks = self.internal.layers
        else:
            self.blocks = list(self.internal.children())[0]

    def _forward_features_internal(self, x):
        """核心前向传播逻辑"""
        m = self.internal
        x = m.patch_embed(x)
        x = m._pos_embed(x)
        if hasattr(m, 'patch_drop'): x = m.patch_drop(x)
        if hasattr(m, 'norm_pre'): x = m.norm_pre(x)

        # 清空 hook 缓存
        self.intermediate_outputs = {}

        for i, block in enumerate(self.blocks):
            if Config.EXP_MODE not in ["BASELINE", "FFN"] and i in Config.TARGET_LAYERS:
                x = self.adapters[str(i)](x)
            else:
                x = block(x)

            if Config.EXP_MODE not in ["BASELINE", "FFN"] and i in Config.TARGET_LAYERS:
                self.intermediate_outputs[i] = x

        x = m.norm(x)
        return x

    def forward_features(self, x):
        x = self._forward_features_internal(x)
        m = self.internal
        if hasattr(m, 'forward_head'):
            return m.forward_head(x, pre_logits=True)
        return x[:, 0]

    def forward(self, x):
        x = self._forward_features_internal(x)
        m = self.internal

        # Pooler
        if hasattr(m, 'forward_head'):
            # timm 模型的标准接口
            return m.forward_head(x)
        else:
            # 手动 Head
            if hasattr(m, 'global_pool') and m.global_pool == 'avg':
                x = x[:, 1:].mean(dim=1)
            else:
                x = x[:, 0]
            return self.classifier_head(x)