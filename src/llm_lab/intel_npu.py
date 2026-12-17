# -*- coding: utf-8 -*-
"""Intel NPU 推理支持：OpenVINO 固定形状前向，仅用于生成阶段。"""
from __future__ import annotations

import copy

import torch

try:
    import openvino as ov
except ImportError:  # 未安装时 npu_available() 返回 False
    ov = None

from .models import GPT


def npu_available() -> bool:
    """本机是否存在 OpenVINO 可用的 NPU（如 Intel AI Boost）。"""
    if ov is None:
        return False
    try:
        return "NPU" in ov.Core().available_devices
    except Exception:
        return False


class _LogitsOnly(torch.nn.Module):
    """把 (logits, loss/state) 统一成只返回 logits。"""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, idx):
        return self.model(idx)[0]


class _NPUCausalSelfAttention(torch.nn.Module):
    """NPU 导出专用的显式因果注意力，复用原 attention 的权重。"""

    def __init__(self, attention, max_len: int) -> None:
        super().__init__()
        self.qkv = attention.qkv
        self.proj = attention.proj
        self.n_head = attention.n_head
        head_dim = attention.qkv.in_features // self.n_head
        scale = torch.sqrt(torch.tensor(float(head_dim)))
        self.register_buffer("attention_scale", scale, persistent=False)
        mask = torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        head_dim = C // self.n_head
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / self.attention_scale
        scores = scores.masked_fill(self.causal_mask[:T, :T], float("-inf"))
        y = torch.softmax(scores, dim=-1) @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class OpenVINONPU:
    """把 (1, max_len) 的固定形状前向编译到 Intel NPU。

    OpenVINO 不支持训练，因此仅在生成阶段替换前向。输入右侧 pad 到固定长度，
    causal 注意力下真实位置的输出不受影响，返回时裁剪回真实长度。
    """

    def __init__(self, model: torch.nn.Module, max_len: int,
                 device: str = "NPU") -> None:
        if ov is None:
            raise RuntimeError("未安装 openvino，无法使用 Intel NPU")
        self.max_len = max_len
        cpu_model = copy.deepcopy(model).cpu().eval()
        # 当前 NPU 驱动编译大型 SDPA 图时会在 ConvertAsyncOpsToTasks 失败；
        # 仅在导出副本中展开为等价算子，训练与原模型仍使用 PyTorch SDPA。
        if isinstance(cpu_model, GPT):
            for block in cpu_model.blocks:
                block.attn = _NPUCausalSelfAttention(block.attn, max_len)
        example = torch.zeros(1, max_len, dtype=torch.long)
        ov_model = ov.convert_model(
            _LogitsOnly(cpu_model).eval(),
            example_input=example,
            input=[ov.PartialShape([1, max_len])],
        )
        if ov_model.is_dynamic():
            ov_model.reshape({0: [1, max_len]})
        self._compiled = ov.compile_model(ov_model, device)

    def __call__(self, idx: torch.Tensor) -> torch.Tensor:
        length = idx.shape[1]
        if length > self.max_len:
            raise ValueError(f"输入长度 {length} 超过 NPU 固定形状 {self.max_len}")
        padded = torch.nn.functional.pad(idx.cpu(), (0, self.max_len - length))
        logits = self._compiled([padded.numpy()])[0]
        return torch.from_numpy(logits[:, :length]).to(idx.device)
