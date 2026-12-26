"""Composite & Custom PyTorch loss engine for global 64x32 AI weather forecasting.

Supports:
  1. Composite Loss Builder: freely blend MSE, MAE (L1), Huber (configurable delta),
     Charbonnier, Zonal Spectral (with wavenumber band emphasis), Spatial Gradient
     (cyclic lon + lat), and Activity/Variance preservation — with optional cos(lat)
     area weighting, per-variable weights, and rollout-step weighting.
  2. Custom PyTorch Loss: user-supplied `def custom_loss(pred, target, ctx): ...`
     with rich physical context (`lat_w`, `lats_deg`, `lons_deg`, `variables`, `var_w`,
     `step_w`, and spatial/spectral helper functions) + Dry-Run verification.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..graph.schema import LAT_SIZE, LON_SIZE
from .loss_config import (
    BUILTIN_LOSS_PRESETS,
    DEFAULT_CUSTOM_LOSS_CODE,
    LossConfig,
    resolve_loss_config,
    summarize_loss_config,
)

__all__ = [
    "BUILTIN_LOSS_PRESETS",
    "DEFAULT_CUSTOM_LOSS_CODE",
    "LossConfig",
    "WeatherLoss",
    "compile_custom_loss_fn",
    "dry_run_loss",
    "latitude_weights",
    "meridional_grad",
    "resolve_loss_config",
    "summarize_loss_config",
    "zonal_fft_abs",
    "zonal_grad",
]


def latitude_weights(latitudes_deg: np.ndarray) -> torch.Tensor:
    """Normalized area weights w_i = cos(lat_i) / mean(cos(lat)). Shape: [32]."""
    w = np.cos(np.deg2rad(latitudes_deg)).astype(np.float32)
    w = np.clip(w, 1e-4, None)
    w = w / w.mean()
    return torch.from_numpy(w)


def zonal_grad(x: torch.Tensor) -> torch.Tensor:
    """Cyclic longitudinal finite difference along dim=-2 (Lon=64)."""
    return torch.roll(x, shifts=-1, dims=-2) - x


def meridional_grad(x: torch.Tensor) -> torch.Tensor:
    """Meridional finite difference along dim=-3 (Lat=32 -> 31)."""
    return x[..., 1:, :, :] - x[..., :-1, :, :]


def zonal_fft_abs(x: torch.Tensor) -> torch.Tensor:
    """Zonal FFT amplitude spectrum along dim=-2 (Lon=64 -> 33)."""
    return torch.fft.rfft(x.float(), dim=-2, norm="ortho").abs()


def compile_custom_loss_fn(code: str) -> Callable[[torch.Tensor, torch.Tensor, dict[str, Any]], torch.Tensor]:
    """Compile user-provided Python code defining `custom_loss(pred, target, ctx)`."""
    if not code or not code.strip():
        raise ValueError("カスタム Loss の Python コードが空です。")
    glb: dict[str, Any] = {
        "__builtins__": __builtins__,
        "torch": torch,
        "nn": nn,
        "F": F,
        "math": math,
        "np": np,
    }
    loc: dict[str, Any] = {}
    exec(compile(code, "<custom_loss>", "exec"), glb, loc)
    fn = loc.get("custom_loss") or glb.get("custom_loss")
    if not callable(fn):
        raise ValueError("コード内に `def custom_loss(pred, target, ctx):` を定義してください。")
    return fn


def _build_spec_k_w(k_bins: int, spectral_band: str, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    k_idx = torch.arange(k_bins, device=device, dtype=dtype)
    if spectral_band == "synoptic":
        k_mask = torch.where(k_idx >= 3, torch.full_like(k_idx, 2.0), torch.ones_like(k_idx))
    elif spectral_band == "high":
        k_mask = torch.where(k_idx >= 6, torch.full_like(k_idx, 3.0), torch.ones_like(k_idx))
    else:
        k_mask = torch.ones_like(k_idx)
    k_mask = k_mask / k_mask.mean()
    return k_mask.view(1, 1, 1, -1, 1)


class WeatherLoss(nn.Module):
    def __init__(
        self,
        latitudes_deg: np.ndarray,
        loss_type: str = "mse",
        spectral_weight: float = 0.0,
        loss_config: LossConfig | dict[str, Any] | None = None,
        variables: list[str] | None = None,
        longitudes_deg: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        if loss_config is not None:
            self.cfg = resolve_loss_config(loss_config, loss_type)
        else:
            # Support legacy direct constructor calls
            self.cfg = resolve_loss_config(None, loss_type)
            if loss_type == "mse_spectral":
                self.cfg = self.cfg.model_copy(update={"spectral_weight": spectral_weight})

        self.variables = list(variables) if variables else ["Z500"]
        lat_w_1d = latitude_weights(latitudes_deg) if self.cfg.use_lat_weight else torch.ones(len(latitudes_deg), dtype=torch.float32)
        self.register_buffer("lat_w", lat_w_1d.view(1, 1, -1, 1, 1))
        self.register_buffer("lats_deg", torch.from_numpy(np.asarray(latitudes_deg, dtype=np.float32)))
        if longitudes_deg is not None:
            lons = np.asarray(longitudes_deg, dtype=np.float32)
        else:
            n_lat = len(latitudes_deg)
            inferred_lon = 240 if n_lat == 121 else (128 if n_lat == 64 else LON_SIZE)
            lons = np.linspace(0.0, 360.0 * (inferred_lon - 1) / inferred_lon, inferred_lon, dtype=np.float32)
        lon_size = len(lons)
        self.register_buffer("lons_deg", torch.from_numpy(lons))

        # Per-variable weights [1, 1, 1, 1, C]
        vw = [max(0.0, float(self.cfg.variable_weights.get(v, 1.0))) for v in self.variables]
        vw_arr = np.array(vw, dtype=np.float32)
        if vw_arr.sum() <= 0:
            vw_arr = np.ones_like(vw_arr)
        vw_arr = vw_arr / vw_arr.mean()
        self.register_buffer("var_w", torch.from_numpy(vw_arr).view(1, 1, 1, 1, -1))

        # Spectral wavenumber band mask [1, 1, 1, K_bins, 1]
        k_bins = lon_size // 2 + 1
        self.register_buffer("spec_k_w", _build_spec_k_w(k_bins, self.cfg.spectral_band))

        self._custom_fn: Callable[[torch.Tensor, torch.Tensor, dict[str, Any]], torch.Tensor] | None = None
        if self.cfg.mode == "custom":
            self._custom_fn = compile_custom_loss_fn(self.cfg.custom_code)

    def _step_weights(self, k_steps: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if k_steps <= 1 or self.cfg.rollout_weight_mode == "uniform":
            return torch.ones((1, k_steps, 1, 1, 1), device=device, dtype=dtype)
        if self.cfg.rollout_weight_mode == "custom" and self.cfg.rollout_step_weights:
            raw = [max(0.0, float(v)) for v in self.cfg.rollout_step_weights]
            if len(raw) < k_steps:
                pad_val = raw[-1] if raw else 1.0
                raw = raw + [pad_val] * (k_steps - len(raw))
            else:
                raw = raw[:k_steps]
            w = torch.tensor(raw, device=device, dtype=dtype)
            if float(w.sum().item()) <= 1e-8:
                return torch.ones((1, k_steps, 1, 1, 1), device=device, dtype=dtype)
        elif self.cfg.rollout_weight_mode == "decay":
            w = torch.tensor([0.75**i for i in range(k_steps)], device=device, dtype=dtype)
        else:  # final_focus
            w = torch.linspace(0.6, 1.4, steps=k_steps, device=device, dtype=dtype)
        w = w / w.mean()
        return w.view(1, k_steps, 1, 1, 1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """pred, target: [B, K, Lat, Lon, C] (or [B, Lat, Lon, C])."""
        if pred.ndim == 4:
            pred = pred.unsqueeze(1)
            target = target.unsqueeze(1)

        k_steps = pred.shape[1]
        c_dim = pred.shape[-1]
        step_w = self._step_weights(k_steps, pred.device, pred.dtype)
        var_w = self.var_w if self.var_w.shape[-1] == c_dim else torch.ones((1, 1, 1, 1, c_dim), device=pred.device, dtype=pred.dtype)

        if self.cfg.mode == "custom" and self._custom_fn is not None:
            ctx = {
                "lat_w": self.lat_w,
                "var_w": var_w,
                "step_w": step_w,
                "lats_deg": self.lats_deg,
                "lons_deg": self.lons_deg,
                "variables": self.variables,
                "zonal_grad": zonal_grad,
                "meridional_grad": meridional_grad,
                "zonal_fft_abs": zonal_fft_abs,
            }
            out = self._custom_fn(pred, target, ctx)
            if not isinstance(out, torch.Tensor):
                raise TypeError(f"custom_loss は torch.Tensor を返す必要があります (got {type(out).__name__})。")
            if out.ndim != 0:
                out = out.mean()
            return out

        w = self.lat_w * var_w * step_w
        err = pred - target
        total: torch.Tensor | None = None

        def add_term(val: torch.Tensor) -> None:
            nonlocal total
            total = val if total is None else (total + val)

        if self.cfg.mse_weight > 0:
            add_term(self.cfg.mse_weight * (err.pow(2) * w).mean())
        if self.cfg.mae_weight > 0:
            add_term(self.cfg.mae_weight * (err.abs() * w).mean())
        if self.cfg.huber_weight > 0:
            delta = max(1e-4, float(self.cfg.huber_delta))
            elem = F.huber_loss(pred, target, reduction="none", delta=delta)
            add_term(self.cfg.huber_weight * (elem * w).mean())
        if self.cfg.charbonnier_weight > 0:
            eps = max(1e-6, float(self.cfg.charbonnier_eps))
            elem = torch.sqrt(err.pow(2) + eps * eps)
            add_term(self.cfg.charbonnier_weight * (elem * w).mean())
        if self.cfg.spectral_weight > 0:
            p_fft = zonal_fft_abs(pred)
            t_fft = zonal_fft_abs(target)
            spec_k_w = (
                self.spec_k_w
                if self.spec_k_w.shape[-2] == p_fft.shape[-2]
                else _build_spec_k_w(p_fft.shape[-2], self.cfg.spectral_band, device=pred.device, dtype=p_fft.dtype)
            )
            spec_w = self.lat_w * var_w * step_w * spec_k_w
            add_term(self.cfg.spectral_weight * ((p_fft - t_fft).pow(2) * spec_w).mean())
        if self.cfg.gradient_weight > 0:
            gx_err = (zonal_grad(pred) - zonal_grad(target)).pow(2) * w
            w_lat_mid = 0.5 * (self.lat_w[:, :, :-1] + self.lat_w[:, :, 1:]) * var_w * step_w
            gy_err = (meridional_grad(pred) - meridional_grad(target)).pow(2) * w_lat_mid
            add_term(self.cfg.gradient_weight * (gx_err.mean() + gy_err.mean()))
        if self.cfg.activity_weight > 0:
            # Match area-weighted spatial std per (B, K, C) to suppress blurring
            w_sp = self.lat_w / self.lat_w.sum(dim=-3, keepdim=True) / pred.shape[-2]
            p_mean = (pred * w_sp).sum(dim=(-3, -2), keepdim=True)
            t_mean = (target * w_sp).sum(dim=(-3, -2), keepdim=True)
            p_std = torch.sqrt(((pred - p_mean).pow(2) * w_sp).sum(dim=(-3, -2)) + 1e-6)
            t_std = torch.sqrt(((target - t_mean).pow(2) * w_sp).sum(dim=(-3, -2)) + 1e-6)
            act_w = (var_w.squeeze(-3).squeeze(-2)) * (step_w.squeeze(-3).squeeze(-2))
            add_term(self.cfg.activity_weight * ((p_std - t_std).pow(2) * act_w).mean())

        if total is None:
            total = (err.pow(2) * w).mean()
        return total


def dry_run_loss(
    loss_config: LossConfig | dict[str, Any],
    variables: list[str] | None = None,
    resolution: str = "64x32",
) -> dict[str, Any]:
    """Validate a composite or custom PyTorch LossConfig via real forward + backward on dummy tensors."""
    from ..graph.schema import get_resolution_spec

    vars_list = list(variables) if variables else ["Z500"]
    c = max(1, len(vars_list))
    spec = get_resolution_spec(resolution)
    lat_size = int(spec["lat_size"])
    lon_size = int(spec["lon_size"])
    if spec["has_poles"]:
        lats = np.linspace(90.0, -90.0, lat_size, dtype=np.float32)
    else:
        half = 90.0 / lat_size
        lats = np.linspace(90.0 - half, -90.0 + half, lat_size, dtype=np.float32)
    lons = np.linspace(0.0, 360.0 * (lon_size - 1) / lon_size, lon_size, dtype=np.float32)
    try:
        cfg = resolve_loss_config(loss_config)
        criterion = WeatherLoss(lats, loss_config=cfg, variables=vars_list, longitudes_deg=lons)
        pred = torch.randn(2, 2, lat_size, lon_size, c, requires_grad=True)
        target = torch.randn(2, 2, lat_size, lon_size, c)
        val = criterion(pred, target)
        if not isinstance(val, torch.Tensor):
            return {"ok": False, "error": f"Loss が torch.Tensor を返しませんでした ({type(val).__name__})。"}
        loss_scalar = float(val.detach().item())
        if not math.isfinite(loss_scalar):
            return {"ok": False, "error": f"Loss 値が有限ではありません (NaN / Inf: {loss_scalar})。"}
        val.backward()
        if pred.grad is None:
            return {"ok": False, "error": "勾配 (pred.grad) が計算されませんでした。計算グラフが切れていないか確認してください。"}
        grad_norm = float(pred.grad.detach().norm().item())
        if not math.isfinite(grad_norm):
            return {"ok": False, "error": f"勾配ノルムが NaN / Inf です ({grad_norm})。"}
        return {
            "ok": True,
            "summary": summarize_loss_config(cfg),
            "sample_loss": round(loss_scalar, 5),
            "grad_norm": round(grad_norm, 5),
            "message": f"OK ({lon_size}×{lat_size}): loss={loss_scalar:.4f}, grad_norm={grad_norm:.4f}（勾配伝播・NaN なし確認済）",
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
