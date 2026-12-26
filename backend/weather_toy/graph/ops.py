"""Pure PyTorch Channel-Last operator library for AtmosToy Studio (zero PyG / C++ deps)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class GroupNormCL(nn.Module):
    """Channel-Last wrapper around nn.GroupNorm."""

    def __init__(self, dim: int, groups: int = 8, eps: float = 1e-5) -> None:
        super().__init__()
        g = max(1, min(groups, dim))
        while dim % g != 0:
            g -= 1
        self.gn = nn.GroupNorm(g, dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            return self.gn(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.gn(x.transpose(1, 2)).transpose(1, 2)


class LayerScaleAdd(nn.Module):
    def __init__(self, dim: int, init_value: float = 1e-2) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), float(init_value)))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + self.gamma * b


class PatchEmbed(nn.Module):
    def __init__(
        self,
        in_dim: int,
        embed_dim: int,
        patch_size: int = 2,
        lat: int = 32,
        lon: int = 64,
        pos_embed: str = "sin2d",
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.lat = lat
        self.lon = lon
        self.grid_h = math.ceil(lat / patch_size)
        self.grid_w = math.ceil(lon / patch_size)
        self.proj = nn.Linear(patch_size * patch_size * in_dim, embed_dim)
        self.pos_mode = pos_embed
        if pos_embed == "learned":
            self.pos = nn.Parameter(torch.zeros(1, self.grid_h * self.grid_w, embed_dim))
            nn.init.trunc_normal_(self.pos, std=0.02)
        elif pos_embed == "sin2d":
            self.register_buffer("pos", self._build_sin2d(self.grid_h, self.grid_w, embed_dim))
        else:
            self.pos = None

    @staticmethod
    def _build_sin2d(h: int, w: int, dim: int) -> torch.Tensor:
        half = max(2, dim // 2)
        y = torch.linspace(0.0, 1.0, h)[:, None]
        x = torch.linspace(0.0, 1.0, w)[None, :]
        freqs = torch.exp(torch.linspace(0.0, math.log(16.0), max(1, half // 2)))
        yy = y[..., None] * freqs * 2.0 * math.pi
        xx = x[..., None] * freqs * 2.0 * math.pi
        pe_y = torch.cat([yy.sin(), yy.cos()], dim=-1).expand(h, w, -1)
        pe_x = torch.cat([xx.sin(), xx.cos()], dim=-1).expand(h, w, -1)
        pe = torch.cat([pe_y, pe_x], dim=-1).reshape(1, h * w, -1)
        if pe.shape[-1] < dim:
            pe = F.pad(pe, (0, dim - pe.shape[-1]))
        return pe[..., :dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        p = self.patch_size
        pad_h = (p - (h % p)) % p
        pad_w = (p - (w % p)) % p
        if pad_h > 0 or pad_w > 0:
            z = x.permute(0, 3, 1, 2)
            if pad_w > 0:
                z = F.pad(z, (0, pad_w, 0, 0), mode="circular")
            if pad_h > 0:
                z = F.pad(z, (0, 0, 0, pad_h), mode="replicate")
            x = z.permute(0, 2, 3, 1)
            h += pad_h
            w += pad_w
        x = x.reshape(b, h // p, p, w // p, p, c).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(b, (h // p) * (w // p), p * p * c)
        tok = self.proj(x)
        return tok + self.pos if self.pos is not None else tok


class Unpatchify(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, patch_size: int = 2, lat: int = 32, lon: int = 64
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.lat = lat
        self.lon = lon
        self.grid_h = math.ceil(lat / patch_size)
        self.grid_w = math.ceil(lon / patch_size)
        self.out_dim = out_dim
        self.proj = nn.Linear(in_dim, patch_size * patch_size * out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _n, _d = x.shape
        p = self.patch_size
        x = self.proj(x).reshape(b, self.grid_h, self.grid_w, p, p, self.out_dim)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, self.grid_h * p, self.grid_w * p, self.out_dim)
        if x.shape[1] != self.lat or x.shape[2] != self.lon:
            x = x[:, : self.lat, : self.lon, :].contiguous()
        return x


class GridToTokens(nn.Module):
    """Pure reshape Grid [B, H, W, D] -> Tokens [B, H*W, D] with optional 2D pos_embed."""

    def __init__(
        self,
        dim: int,
        lat: int = 32,
        lon: int = 64,
        pos_embed: str = "sin2d",
    ) -> None:
        super().__init__()
        self.lat = lat
        self.lon = lon
        self.pos_mode = pos_embed
        if pos_embed == "learned":
            self.pos = nn.Parameter(torch.zeros(1, lat * lon, dim))
            nn.init.trunc_normal_(self.pos, std=0.02)
        elif pos_embed == "sin2d":
            self.register_buffer("pos", PatchEmbed._build_sin2d(lat, lon, dim))
        else:
            self.pos = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        tok = x.reshape(b, h * w, c)
        if self.pos is not None and self.pos.shape[1] == h * w:
            return tok + self.pos
        return tok


class TokensToGrid(nn.Module):
    """Pure reshape Tokens [B, H*W, D] -> Grid [B, H, W, D]."""

    def __init__(self, lat: int = 32, lon: int = 64) -> None:
        super().__init__()
        self.lat = lat
        self.lon = lon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        if n != self.lat * self.lon:
            raise ValueError(
                f"TokensToGrid expected {self.lat * self.lon} tokens ({self.lat}x{self.lon}), got {n}"
            )
        return x.reshape(b, self.lat, self.lon, c)


def spherical_pad_2d(x_nchw: torch.Tensor, pad: int, mode: str = "spherical") -> torch.Tensor:
    if pad == 0:
        return x_nchw
    if mode == "zero":
        return F.pad(x_nchw, (pad, pad, pad, pad), mode="constant", value=0.0)
    # Periodic longitude wrap (0 deg <-> 360 deg), safe even if pad >= W on tiny downsampled grids
    x = x_nchw
    rem_w = pad
    while rem_w > 0:
        step = min(rem_w, max(1, x.shape[-1] - 1))
        x = F.pad(x, (step, step, 0, 0), mode="circular")
        rem_w -= step
    if mode == "cylindrical" or pad > x.shape[2]:
        return F.pad(x, (0, 0, pad, pad), mode="replicate")
    # Spherical pole-crossing wrap: roll longitude by 180 deg across north & south poles
    half_lon = x.shape[-1] // 2
    north = torch.roll(x[:, :, :pad, :].flip(dims=[2]), shifts=half_lon, dims=-1)
    south = torch.roll(x[:, :, -pad:, :].flip(dims=[2]), shifts=half_lon, dims=-1)
    return torch.cat([north, x, south], dim=2)


class CircularConv2d(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        kernel_size: int = 3,
        pad_mode: str = "spherical",
        dilation: int = 1,
        depthwise: bool = False,
    ) -> None:
        super().__init__()
        self.dilation = max(1, int(dilation))
        self.depthwise = bool(depthwise)
        self.pad = (kernel_size // 2) * self.dilation
        self.pad_mode = pad_mode
        actual_out = in_dim if self.depthwise else out_dim
        groups = in_dim if self.depthwise else 1
        self.conv = nn.Conv2d(
            in_dim,
            actual_out,
            kernel_size=kernel_size,
            padding=0,
            dilation=self.dilation,
            groups=groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.permute(0, 3, 1, 2)
        z = spherical_pad_2d(z, self.pad, self.pad_mode)
        return self.conv(z).permute(0, 2, 3, 1)


class GridDownsample(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, scale: int = 2) -> None:
        super().__init__()
        self.scale = scale
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=scale, stride=scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.permute(0, 3, 1, 2)
        h, w = z.shape[2], z.shape[3]
        pad_h = (self.scale - (h % self.scale)) % self.scale
        pad_w = (self.scale - (w % self.scale)) % self.scale
        if pad_w > 0:
            z = F.pad(z, (0, pad_w, 0, 0), mode="circular")
        if pad_h > 0:
            z = F.pad(z, (0, 0, 0, pad_h), mode="replicate")
        return self.conv(z).permute(0, 2, 3, 1)


class GridUpsample(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        scale: int = 2,
        max_lat: int | None = None,
        max_lon: int | None = None,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.max_lat = max_lat
        self.max_lon = max_lon
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.permute(0, 3, 1, 2)
        out_h = z.shape[2] * self.scale
        out_w = z.shape[3] * self.scale
        if self.max_lat is not None and out_h > self.max_lat:
            out_h = self.max_lat
        if self.max_lon is not None and out_w > self.max_lon:
            out_w = self.max_lon
        z = F.interpolate(z, size=(out_h, out_w), mode="bilinear", align_corners=False)
        return self.proj(z.permute(0, 2, 3, 1))


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class SpectralConv2d(nn.Module):
    """Lightweight AFNO/FNO-style 2D FFT spatial mixer (Channel-Last)."""

    def __init__(self, dim: int, modes_lat: int = 12, modes_lon: int = 20) -> None:
        super().__init__()
        self.modes_lat = modes_lat
        self.modes_lon = modes_lon
        self.w_real = nn.Linear(dim, dim)
        self.w_imag = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from contextlib import nullcontext

        b, h, w, _d = x.shape
        # Disable autocast and compute FFT + complex linear in fp32 for stability under bf16/fp16 AMP
        orig_dtype = x.dtype
        ctx = (
            torch.amp.autocast(device_type=x.device.type, enabled=False)
            if x.device.type in ("cuda", "cpu")
            else nullcontext()
        )
        with ctx:
            spec = torch.fft.rfft2(x.float(), dim=(1, 2), norm="ortho")
            ml = min(self.modes_lat, h)
            mn = min(self.modes_lon, spec.shape[2])
            out = torch.zeros_like(spec)
            sl = spec[:, :ml, :mn, :]
            r = self.w_real(sl.real) - self.w_imag(sl.imag)
            im = self.w_real(sl.imag) + self.w_imag(sl.real)
            out[:, :ml, :mn, :] = torch.complex(r.float(), im.float())
            y = torch.fft.irfft2(out, s=(h, w), dim=(1, 2), norm="ortho")
        return y.to(orig_dtype)


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, ratio: float = 4.0, act: str = "gelu") -> None:
        super().__init__()
        hidden = max(4, int(round(in_dim * ratio)))
        self.act_name = act
        self.fc1 = nn.Linear(in_dim, hidden * 2 if act == "swiglu" else hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        if self.act_name == "swiglu":
            u, v = h.chunk(2, dim=-1)
            h = F.silu(u) * v
        elif self.act_name == "silu":
            h = F.silu(h)
        else:
            h = F.gelu(h)
        return self.fc2(h)


class ForecastHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_vars: int,
        mode: str = "residual_diff_norm",
        tendency_scale: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.proj = nn.Linear(in_dim, out_vars)
        # Initialize projection near zero for stable residual starts
        if mode != "direct":
            nn.init.normal_(self.proj.weight, std=0.01)
            nn.init.zeros_(self.proj.bias)
        scale = torch.tensor(tendency_scale, dtype=torch.float32) if tendency_scale else torch.ones(out_vars)
        self.register_buffer("tendency_scale", scale)

    def forward(self, delta: torch.Tensor, base: torch.Tensor | None = None) -> torch.Tensor:
        pred = self.proj(delta)
        if self.mode == "direct" or base is None:
            return pred
        if pred.ndim == 4 and base.ndim == 4 and pred.shape[1:3] != base.shape[1:3]:
            pred = pred[:, : base.shape[1], : base.shape[2], :]
        if self.mode == "residual_diff_norm":
            return base + pred * self.tendency_scale
        return base + pred
