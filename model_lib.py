import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config


class AdaLoRALayer(nn.Module):
    """
    真正的 AdaLoRA 实现: W = P * Lambda * Q
    维护奇异值的敏感度并进行动态 Rank 分配
    """

    def __init__(self, in_features, out_features, rank=Config.ADALORA_INIT_RANK):
        super().__init__()
        self.rank = rank
        self.in_features = in_features
        self.out_features = out_features

        # SVD Components
        # P: [In, Rank], Q: [Rank, Out], Lambda: [Rank]
        self.lora_P = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_Q = nn.Parameter(torch.zeros(rank, out_features))
        self.rank_scale = nn.Parameter(torch.randn(rank) * 0.01 + 1.0)  # Lambda (Singular Values)

        self.scaling = Config.LORA_ALPHA / rank

        # Sensitivity Tracking (不参与梯度更新)
        self.register_buffer('sensitivity', torch.zeros(rank))
        self.register_buffer('mask', torch.ones(rank))  # 1 表示保留，0 表示剪枝

    def forward(self, x):
        # x: [..., In]
        # masked_lambda = Lambda * Mask
        effective_lambda = self.rank_scale * self.mask

        # W_delta = P @ diag(Lambda) @ Q
        # 优化计算顺序: x @ P -> * Lambda -> @ Q
        x_mapped = x @ self.lora_P
        x_scaled = x_mapped * effective_lambda.view(1, 1, -1)  # Broadcasting
        delta = x_scaled @ self.lora_Q

        return delta * self.scaling

    def update_sensitivity(self):
        """计算当前 step 的敏感度 (Magnitude * Gradient)"""
        # I_k = |Lambda_k * Grad_Lambda_k| + ...
        # 这里简化为对 Lambda 的敏感度
        if self.rank_scale.grad is not None:
            s = (self.rank_scale * self.rank_scale.grad).abs().detach()
            # 指数移动平均
            beta = Config.ADALORA_BETA1
            self.sensitivity = beta * self.sensitivity + (1 - beta) * s


class LoRALayer(nn.Module):
    """标准 LoRA 实现: W = A * B"""

    def __init__(self, in_features, out_features, rank=Config.LORA_RANK):
        super().__init__()
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        self.scaling = Config.LORA_ALPHA / rank

    def forward(self, x):
        return (x @ self.lora_A @ self.lora_B) * self.scaling


class SHARPViT(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        # 适配不同库 (timm vs transformers)
        self.internal = getattr(self.base_model, 'timm_model', self.base_model)

        model_conf = Config.get_current_model_config()
        self.embed_dim = model_conf['embed_dim']
        self.target_layers = model_conf.get('sharp_target_layers', [])

        # 1. 冻结骨干
        for param in self.base_model.parameters():
            param.requires_grad = (Config.EXP_MODE == "FFN")

        # 2. 替换/初始化分类头
        self._init_head()

        # 3. 初始化 PEFT 组件 (LoRA / AdaLoRA / SHARP)
        self.adapters = nn.ModuleDict()
        self.intermediate_outputs = {}

        self._setup_architecture()

    def _init_head(self):
        head_attr = None
        for attr in ['head', 'fc', 'classifier']:
            if hasattr(self.internal, attr):
                head_attr = attr
                break
        if head_attr:
            old_layer = getattr(self.internal, head_attr)
            in_f = old_layer.in_features if isinstance(old_layer, nn.Linear) else self.embed_dim
            self.classifier_head = nn.Linear(in_f, Config.NUM_CLASSES)
            setattr(self.internal, head_attr, self.classifier_head)
        else:
            self.classifier_head = nn.Linear(self.embed_dim, Config.NUM_CLASSES)

    def _setup_architecture(self):
        """根据模式决定网络结构"""
        mode = Config.EXP_MODE

        # 获取 Blocks
        if hasattr(self.internal, 'blocks'):
            blocks = self.internal.blocks
        elif hasattr(self.internal, 'layers'):
            blocks = self.internal.layers
        else:
            blocks = list(self.internal.children())[0]
        self.blocks = blocks

        # 逻辑分支
        if "SHARP" in mode:
            # SHARP 模式：跳过某些层，用 Adapter 替代
            # Adapter 插入在 target_layers 的位置
            for i in self.target_layers:
                if "ADALORA" in mode:
                    self.adapters[str(i)] = AdaLoRALayer(self.embed_dim, self.embed_dim)
                else:
                    self.adapters[str(i)] = LoRALayer(self.embed_dim, self.embed_dim)

        elif mode in ["LORA", "ADALORA"]:
            # 标准 PEFT 模式：所有层都保留，Adapter 并联在 ATTN/MLP 旁 (这里简化为 Block 旁路)
            # 为了通用性，我们在每一层 Block 后并联一个 Adapter
            for i in range(len(self.blocks)):
                if mode == "ADALORA":
                    self.adapters[str(i)] = AdaLoRALayer(self.embed_dim, self.embed_dim)
                else:
                    self.adapters[str(i)] = LoRALayer(self.embed_dim, self.embed_dim)

    def forward(self, x):
        # Embedding
        m = self.internal
        x = m.patch_embed(x)
        x = m._pos_embed(x)
        if hasattr(m, 'patch_drop'): x = m.patch_drop(x)

        self.intermediate_outputs = {}  # 清空 Cache

        for i, block in enumerate(self.blocks):
            layer_id = str(i)

            # --- 分支逻辑 ---
            if "SHARP" in Config.EXP_MODE:
                if i in self.target_layers:
                    # SHARP: 跳过 Block，只跑 Adapter
                    adapter_out = self.adapters[layer_id](x)
                    x = x + adapter_out  # Residual
                    self.intermediate_outputs[i] = x  # 记录用于 SLW
                else:
                    # 保留层
                    x = block(x)

            elif Config.EXP_MODE in ["LORA", "ADALORA"]:
                # Standard PEFT: Block + Adapter
                block_out = block(x)
                if layer_id in self.adapters:
                    adapter_out = self.adapters[layer_id](x)
                    x = block_out + adapter_out
                else:
                    x = block_out

            else:
                # Baseline / FFN
                x = block(x)

        x = m.norm(x)

        # Pooling & Head
        if hasattr(m, 'forward_head'):
            return m.forward_head(x)
        else:
            if hasattr(m, 'global_pool') and m.global_pool == 'avg':
                x = x[:, 1:].mean(dim=1)
            else:
                x = x[:, 0]
            return self.classifier_head(x)