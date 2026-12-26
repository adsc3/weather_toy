"""Torch/NumPy-free loss configuration schemas, built-in presets, and summarizers.

Separated from `losses.py` so FastAPI UI-only mode (`pip install -e .` without `[ml]`)
can validate configs, serve `/api/losses`, and run simulated training without requiring
PyTorch or NumPy at import time.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class LossConfig(BaseModel):
    mode: Literal["composite", "custom"] = "composite"
    # Composite terms (weight == 0 disables term)
    mse_weight: float = 1.0
    mae_weight: float = 0.0
    huber_weight: float = 0.0
    huber_delta: float = 1.0
    charbonnier_weight: float = 0.0
    charbonnier_eps: float = 1e-3
    spectral_weight: float = 0.0
    spectral_band: Literal["all", "synoptic", "high"] = "synoptic"
    gradient_weight: float = 0.0
    activity_weight: float = 0.0
    # Weighting controls
    use_lat_weight: bool = True
    variable_weights: dict[str, float] = Field(default_factory=dict)
    rollout_weight_mode: Literal["uniform", "decay", "final_focus", "custom"] = "uniform"
    rollout_step_weights: list[float] = Field(default_factory=list)
    # Custom PyTorch loss (mode == "custom")
    custom_name: str = ""
    custom_code: str = ""


DEFAULT_CUSTOM_LOSS_CODE = '''def custom_loss(pred, target, ctx):
    """Custom PyTorch Loss for AtmosToy Studio.

    Args:
        pred, target: Tensor [B, K, H, W, C] (normalized physical space)
        ctx: dict with keys:
            - lat_w:      Tensor [1, 1, H, 1, 1] normalized cos(lat) area weights
            - var_w:      Tensor [1, 1, 1, 1, C] per-variable weights
            - step_w:     Tensor [1, K, 1, 1, 1] rollout step weights
            - lats_deg:   Tensor [H] (North -> South)
            - lons_deg:   Tensor [W] (0 -> 360)
            - variables:  list[str] e.g. ['Z500']
            - zonal_grad(x), meridional_grad(x), zonal_fft_abs(x)
    Returns:
        Scalar Tensor with grad_fn attached.
    """
    w = ctx["lat_w"] * ctx["var_w"] * ctx["step_w"]
    err = pred - target

    # Example: Extreme-aware Huber (delta=0.75) + synoptic spectral + gradient sharpness
    huber = F.huber_loss(pred, target, reduction="none", delta=0.75)
    spatial = (huber * w).mean()

    gx_p, gx_t = ctx["zonal_grad"](pred), ctx["zonal_grad"](target)
    gy_p, gy_t = ctx["meridional_grad"](pred), ctx["meridional_grad"](target)
    grad_loss = ((gx_p - gx_t).pow(2) * w).mean() + ((gy_p - gy_t).pow(2)).mean()

    spec_p, spec_t = ctx["zonal_fft_abs"](pred), ctx["zonal_fft_abs"](target)
    spec_loss = ((spec_p - spec_t).pow(2) * ctx["lat_w"]).mean()

    return spatial + 0.12 * spec_loss + 0.15 * grad_loss
'''


BUILTIN_LOSS_PRESETS: list[dict[str, Any]] = [
    {
        "id": "preset_pure_mse",
        "name": "Pure Lat-MSE（デフォルト・標準）",
        "description": "純粋な cos(lat) 面積重み付き MSE。WeatherBench 標準ベースライン（RMSE 最小化に最適）。",
        "builtin": True,
        "loss_config": LossConfig(mse_weight=1.0, spectral_weight=0.0).model_dump(),
    },
    {
        "id": "preset_pure_mae",
        "name": "Pure Lat-MAE（L1・シャープ傾向）",
        "description": "純粋な cos(lat) 面積重み付き MAE (L1)。外れ値の影響を抑え、MSE より場がぼやけにくい。",
        "builtin": True,
        "loss_config": LossConfig(mse_weight=0.0, mae_weight=1.0, spectral_weight=0.0).model_dump(),
    },
    {
        "id": "preset_mse_spectral",
        "name": "MSE + Spectral（ぼやけ抑制）",
        "description": "面積重み付き MSE に東西 FFT スペクトル一致項を加えたバランス構成。",
        "builtin": True,
        "loss_config": LossConfig(mse_weight=1.0, spectral_weight=0.15, spectral_band="synoptic").model_dump(),
    },
    {
        "id": "preset_huber_mix",
        "name": "Huber (δ=0.75) + MSE + Spectral",
        "description": "外れ値（極端な低気圧・ブロッキング）に頑健な Huber と MSE/Spectral のハイブリッド。",
        "builtin": True,
        "loss_config": LossConfig(
            mse_weight=0.4, huber_weight=0.6, huber_delta=0.75, spectral_weight=0.15, spectral_band="synoptic"
        ).model_dump(),
    },
    {
        "id": "preset_anti_blur",
        "name": "Anti-Blur（MSE + 空間勾配 + スペクトル + 活動度）",
        "description": "前線・トラフのシャープさと空間分散（Activity Ratio）を強く維持する構成。",
        "builtin": True,
        "loss_config": LossConfig(
            mse_weight=0.8,
            mae_weight=0.2,
            spectral_weight=0.2,
            spectral_band="high",
            gradient_weight=0.2,
            activity_weight=0.1,
        ).model_dump(),
    },
    {
        "id": "preset_mae_l1",
        "name": "Lat-MAE (L1) + Charbonnier",
        "description": "L1 系誤差で中央値的なシャープな予報を狙う実験用構成。",
        "builtin": True,
        "loss_config": LossConfig(mse_weight=0.0, mae_weight=0.7, charbonnier_weight=0.3, spectral_weight=0.0).model_dump(),
    },
    {
        "id": "preset_custom_extreme",
        "name": "Custom PyTorch テンプレート（極端値重視）",
        "description": "Python コードで自由に PyTorch Loss を記述する出発点テンプレート。",
        "builtin": True,
        "loss_config": LossConfig(
            mode="custom",
            custom_name="Extreme-Aware Huber+Grad+Spec",
            custom_code=DEFAULT_CUSTOM_LOSS_CODE,
        ).model_dump(),
    },
]


def resolve_loss_config(
    loss_config: LossConfig | dict[str, Any] | None = None,
    legacy_loss_type: str = "mse",
) -> LossConfig:
    """Normalize either structured LossConfig or legacy loss_type string into LossConfig."""
    if loss_config is not None:
        if isinstance(loss_config, LossConfig):
            return loss_config
        return LossConfig.model_validate(loss_config)
    if legacy_loss_type == "mse_spectral":
        return LossConfig(mse_weight=1.0, spectral_weight=0.15, spectral_band="all")
    if legacy_loss_type == "huber":
        return LossConfig(mse_weight=0.0, huber_weight=1.0, huber_delta=1.0, spectral_weight=0.0)
    if legacy_loss_type == "mae":
        return LossConfig(mse_weight=0.0, mae_weight=1.0, spectral_weight=0.0)
    return LossConfig(mse_weight=1.0, spectral_weight=0.0)


def summarize_loss_config(cfg: LossConfig) -> str:
    """Short human-readable summary for Run tables & Diff views."""
    if cfg.mode == "custom":
        return f"Custom({cfg.custom_name or 'PyTorch'})"
    terms: list[str] = []
    if cfg.mse_weight > 0:
        terms.append(f"{cfg.mse_weight:g}*MSE")
    if cfg.mae_weight > 0:
        terms.append(f"{cfg.mae_weight:g}*MAE")
    if cfg.huber_weight > 0:
        terms.append(f"{cfg.huber_weight:g}*Huber(δ={cfg.huber_delta:g})")
    if cfg.charbonnier_weight > 0:
        terms.append(f"{cfg.charbonnier_weight:g}*Charb")
    if cfg.spectral_weight > 0:
        terms.append(f"{cfg.spectral_weight:g}*Spec[{cfg.spectral_band}]")
    if cfg.gradient_weight > 0:
        terms.append(f"{cfg.gradient_weight:g}*Grad")
    if cfg.activity_weight > 0:
        terms.append(f"{cfg.activity_weight:g}*Act")
    if not terms:
        terms.append("MSE(fallback)")
    flags: list[str] = []
    if not cfg.use_lat_weight:
        flags.append("no-latW")
    if cfg.rollout_weight_mode == "custom" and cfg.rollout_step_weights:
        w_str = ",".join(f"{max(0.0, float(v)):g}" for v in cfg.rollout_step_weights[:8])
        flags.append(f"roll=[{w_str}]")
    elif cfg.rollout_weight_mode != "uniform":
        flags.append(f"roll={cfg.rollout_weight_mode}")
    tail = f" ({', '.join(flags)})" if flags else ""
    return " + ".join(terms) + tail
