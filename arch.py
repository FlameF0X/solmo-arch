"""SoLMo-100M architecture"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class SoLMoConfig:
    vocab_size: int
    seq_len: int = 1024
    d_model: int = 512
    n_layers: int = 29
    d_ff: int = 1536
    min_tau: float = 1.0
    max_tau: float = 1024.0
    architecture: str = "SoLMoDiagonalSSM"
    attention: bool = False
    tied_embeddings: bool = True
    grad_checkpointing: bool = False
    act_grad_clip_norm: float = 0.0
    act_grad_clip_layers: Optional[List[int]] = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(dtype=x.dtype)


class DiagonalSSM(nn.Module):
    """Channel-wise SSM: s[t] = a*s[t-1] + (1-a)*SiLU(u[t])."""

    def __init__(self, dim: int, min_tau: float, max_tau: float):
        super().__init__()
        self.in_proj = nn.Linear(dim, 2 * dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        taus = torch.logspace(math.log10(min_tau), math.log10(max_tau), dim)
        self.log_tau = nn.Parameter(torch.log(taus))

    def decay(self) -> torch.Tensor:
        tau = self.log_tau.float().clamp(math.log(0.5), math.log(16_384.0)).exp()
        return torch.exp(-1.0 / tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _batch, length, _dim = x.shape
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(u).float()
        gate = torch.sigmoid(gate)

        a = self.decay().to(device=x.device)
        t = torch.arange(length, device=x.device, dtype=torch.float32).unsqueeze(1)
        kernel = (1.0 - a).unsqueeze(0) * torch.exp(t * torch.log(a).unsqueeze(0))

        fft_length = 1 << (2 * length - 1).bit_length()
        u_f = torch.fft.rfft(u, n=fft_length, dim=1)
        k_f = torch.fft.rfft(kernel, n=fft_length, dim=0).unsqueeze(0)
        states = torch.fft.irfft(u_f * k_f, n=fft_length, dim=1)[:, :length, :]
        gated = states.to(dtype=gate.dtype) * gate
        return self.out_proj(gated)

    def step(self, x: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        a = self.decay().to(device=x.device, dtype=torch.float32)
        next_state = a * state.float() + (1.0 - a) * F.silu(u.float())
        output = self.out_proj((next_state * torch.sigmoid(gate.float())).to(dtype=x.dtype))
        return output, next_state


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=True)
        self.up_proj = nn.Linear(dim, hidden, bias=True)
        self.down_proj = nn.Linear(hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SoLMoBlock(nn.Module):
    def __init__(self, dim: int, d_ff: int, min_tau: float, max_tau: float):
        super().__init__()
        self.norm_ssm = RMSNorm(dim)
        self.ssm = DiagonalSSM(dim, min_tau, max_tau)
        self.norm_ffn = RMSNorm(dim)
        self.ffn = SwiGLU(dim, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ssm(self.norm_ssm(x))
        x = x + self.ffn(self.norm_ffn(x))
        return x

    def step(self, x: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y, new_state = self.ssm.step(self.norm_ssm(x), state)
        x = x + y
        x = x + self.ffn(self.norm_ffn(x))
        return x, new_state


class ActivationGradClip(torch.autograd.Function):
    """Identity in forward; clips the gradient per sequence in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, max_norm: float, scale: float = 1.0) -> torch.Tensor:
        ctx.max_norm = float(max_norm)
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        limit = ctx.max_norm * ctx.scale
        g = grad.float()
        norm = g.flatten(1).norm(dim=1).view(-1, 1, 1)
        factor = (limit / (norm + 1e-6)).clamp(max=1.0)
        return (g * factor).to(grad.dtype), None, None


class SoLMoLM(nn.Module):
    def __init__(self, config: SoLMoConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([
            SoLMoBlock(config.d_model, config.d_ff, config.min_tau, config.max_tau)
            for _ in range(config.n_layers)
        ])
        self.final_norm = RMSNorm(config.d_model)
        self.apply(self._init_weights)

        residual_std = 0.02 / math.sqrt(2.0 * config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.ssm.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.zeros_(block.ssm.out_proj.bias)
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=residual_std)
            nn.init.zeros_(block.ffn.down_proj.bias)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        activation_dtype: Optional[torch.dtype] = None,
        grad_scale: float = 1.0,
    ) -> torch.Tensor:
        x = self.embed(input_ids)
        if activation_dtype is not None:
            x = x.to(dtype=activation_dtype)
        clip_layers = self.config.act_grad_clip_layers
        clip_norm = self.config.act_grad_clip_norm
        for i, block in enumerate(self.blocks):
            if self.training and self.config.grad_checkpointing and x.requires_grad:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
            clip_here = clip_layers is None or i in clip_layers
            if self.training and clip_here and clip_norm > 0:
                x = ActivationGradClip.apply(x, clip_norm, grad_scale)
        x = self.final_norm(x)
        return F.linear(x, self.embed.weight)

    @torch.no_grad()
    def step(
        self,
        input_ids: torch.Tensor,
        states: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Single-token recurrent inference. input_ids shape: [batch]."""
        if states is None:
            states = [
                torch.zeros(input_ids.shape[0], self.config.d_model, device=input_ids.device)
                for _ in self.blocks
            ]
        x = self.embed(input_ids)
        new_states: List[torch.Tensor] = []
        for block, state in zip(self.blocks, states):
            x, new_state = block.step(x, state)
            new_states.append(new_state)
        logits = F.linear(self.final_norm(x), self.embed.weight)
        return logits, new_states


def parameter_count(config: SoLMoConfig) -> int:
    d, f, n, v = config.d_model, config.d_ff, config.n_layers, config.vocab_size
    embedding = v * d
    per_block = (
        (2 * d * d + 2 * d)
        + (d * d + d)
        + d
        + d + d
        + (d * f + f) + (d * f + f)
        + (f * d + d)
    )
    return embedding + n * per_block + d
