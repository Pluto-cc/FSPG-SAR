"""Standalone ResT-Lite encoder reused from SPG-Lite.

The module is intentionally kept architecturally compatible with the original
SPG-Lite encoder so its backbone weights can be loaded without depending on an
external ``SPG-Lite`` source directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import torch
import torch.nn as nn

try:
    from timm.layers import DropPath, trunc_normal_
except ImportError:
    try:  # timm < 0.9
        from timm.models.layers import DropPath, trunc_normal_
    except ImportError:
        # Keep FSPG-SAR deployable without timm.  These two small utilities are
        # the only timm features used by ResT-Lite.
        trunc_normal_ = nn.init.trunc_normal_

        class DropPath(nn.Module):
            def __init__(self, drop_prob: float = 0.0):
                super().__init__()
                self.drop_prob = float(drop_prob)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if self.drop_prob == 0.0 or not self.training:
                    return x
                keep = 1.0 - self.drop_prob
                shape = (x.shape[0],) + (1,) * (x.ndim - 1)
                mask = x.new_empty(shape).bernoulli_(keep)
                return x * mask / keep


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool,
        sr_ratio: int,
        apply_transform: bool,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(
                dim,
                dim,
                kernel_size=sr_ratio + 1,
                stride=sr_ratio,
                padding=sr_ratio // 2,
                groups=dim,
            )
            self.sr_norm = nn.LayerNorm(dim)
        self.apply_transform = apply_transform and num_heads > 1
        if self.apply_transform:
            self.transform_conv = nn.Conv2d(num_heads, num_heads, 1)
            self.transform_norm = nn.InstanceNorm2d(num_heads)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, tokens, channels = x.shape
        head_dim = channels // self.num_heads
        query = self.q(x).reshape(batch, tokens, self.num_heads, head_dim)
        query = query.permute(0, 2, 1, 3)
        if self.sr_ratio > 1:
            reduced = x.permute(0, 2, 1).reshape(batch, channels, height, width)
            reduced = self.sr(reduced).reshape(batch, channels, -1).permute(0, 2, 1)
            reduced = self.sr_norm(reduced)
            key_value = self.kv(reduced)
        else:
            key_value = self.kv(x)
        key_value = key_value.reshape(
            batch, -1, 2, self.num_heads, head_dim
        ).permute(2, 0, 3, 1, 4)
        key, value = key_value[0], key_value[1]
        attention = (query @ key.transpose(-2, -1)) * self.scale
        if self.apply_transform:
            attention = self.transform_conv(attention).softmax(dim=-1)
            attention = self.transform_norm(attention)
        else:
            attention = attention.softmax(dim=-1)
        attention = self.attn_drop(attention)
        output = (attention @ value).transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj_drop(self.proj(output))


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        qkv_bias: bool,
        sr_ratio: int,
        apply_transform: bool,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(
            dim,
            num_heads,
            qkv_bias,
            sr_ratio,
            apply_transform,
            attn_drop,
            drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), height, width))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PixelAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.pa_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sigmoid(self.pa_conv(x))


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int, in_channels: int, out_channels: int):
        super().__init__()
        self.patch_size = patch_size
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=patch_size + 1,
            stride=patch_size,
            padding=patch_size // 2,
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.pos = PixelAttention(out_channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        x = self.pos(self.norm(self.conv(x)))
        height, width = x.shape[-2:]
        return x.flatten(2).transpose(1, 2), (height, width)


class BasicStem(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        hidden = out_channels // 2
        self.conv1 = nn.Conv2d(in_channels, hidden, 3, stride=2, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(hidden)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(hidden)
        self.conv3 = nn.Conv2d(hidden, out_channels, 3, stride=2, padding=1, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.pos = PixelAttention(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.norm1(self.conv1(x)))
        x = self.act(self.norm2(self.conv2(x)))
        return self.pos(self.conv3(x))


class ResTLite(nn.Module):
    """Four-stage ResT-Lite returning feature maps at 1/4 to 1/32 scale."""

    def __init__(
        self,
        in_channels: int = 1,
        embed_dims: Sequence[int] = (64, 128, 256, 512),
        num_heads: Sequence[int] = (1, 2, 4, 8),
        mlp_ratios: Sequence[float] = (4.0, 4.0, 4.0, 4.0),
        depths: Sequence[int] = (2, 2, 2, 2),
        sr_ratios: Sequence[int] = (8, 4, 2, 1),
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        if not all(len(values) == 4 for values in (embed_dims, num_heads, mlp_ratios, depths, sr_ratios)):
            raise ValueError("All ResT stage specifications must contain four values")
        self.embed_dims = tuple(int(value) for value in embed_dims)
        self.stem = BasicStem(in_channels, self.embed_dims[0])
        self.patch_embed_2 = PatchEmbed(2, self.embed_dims[0], self.embed_dims[1])
        self.patch_embed_3 = PatchEmbed(2, self.embed_dims[1], self.embed_dims[2])
        self.patch_embed_4 = PatchEmbed(2, self.embed_dims[2], self.embed_dims[3])

        rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        offset = 0
        stages = []
        for index in range(4):
            blocks = nn.ModuleList(
                [
                    Block(
                        self.embed_dims[index],
                        num_heads[index],
                        mlp_ratios[index],
                        True,
                        sr_ratios[index],
                        True,
                        drop_rate,
                        attn_drop_rate,
                        rates[offset + block_index],
                    )
                    for block_index in range(depths[index])
                ]
            )
            stages.append(blocks)
            offset += depths[index]
        self.stage1, self.stage2, self.stage3, self.stage4 = stages
        self.norm = nn.LayerNorm(self.embed_dims[3])
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @staticmethod
    def _run_stage(
        tokens: torch.Tensor,
        blocks: nn.ModuleList,
        height: int,
        width: int,
        final_norm: nn.Module = None,
    ) -> torch.Tensor:
        for block in blocks:
            tokens = block(tokens, height, width)
        if final_norm is not None:
            tokens = final_norm(tokens)
        batch = tokens.shape[0]
        return tokens.permute(0, 2, 1).reshape(batch, -1, height, width)

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        height, width = x.shape[-2:]
        x1 = self._run_stage(x.flatten(2).transpose(1, 2), self.stage1, height, width)

        tokens, (height, width) = self.patch_embed_2(x1)
        x2 = self._run_stage(tokens, self.stage2, height, width)
        tokens, (height, width) = self.patch_embed_3(x2)
        x3 = self._run_stage(tokens, self.stage3, height, width)
        tokens, (height, width) = self.patch_embed_4(x3)
        x4 = self._run_stage(tokens, self.stage4, height, width, self.norm)
        return x1, x2, x3, x4

    def load_backbone(self, checkpoint: str) -> Tuple[int, int]:
        """Load compatible SPG-Lite/ResT weights and return loaded/total counts."""

        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"ResT checkpoint does not exist: {path}")
        payload = torch.load(path, map_location="cpu")
        if isinstance(payload, dict):
            for key in ("model_state", "model_state_dict", "state_dict", "model"):
                if key in payload and isinstance(payload[key], dict):
                    payload = payload[key]
                    break
        own = self.state_dict()
        compatible = {}
        for name, value in payload.items():
            clean = name
            for prefix in ("module.encoder.", "encoder.", "module."):
                if clean.startswith(prefix):
                    clean = clean[len(prefix):]
                    break
            if clean in own and own[clean].shape == value.shape:
                compatible[clean] = value
        self.load_state_dict(compatible, strict=False)
        return len(compatible), len(own)


def rest_lite(
    pretrained: bool = False,
    weight_path: str = None,
    in_chans: int = 1,
    **kwargs,
) -> ResTLite:
    model = ResTLite(in_channels=in_chans, **kwargs)
    if pretrained:
        if not weight_path:
            raise ValueError("pretrained=True requires weight_path")
        model.load_backbone(weight_path)
    return model


__all__ = ["ResTLite", "rest_lite"]
