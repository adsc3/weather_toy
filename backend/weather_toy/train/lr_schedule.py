"""Torch-free learning rate scheduling engine for AtmosToy Studio.

Supports per-batch continuous fractional-epoch scheduling for:
  - cosine (global or per-stage cosine annealing with optional linear warmup)
  - constant (fixed LR with optional linear warmup)
  - plateau (epoch-end ReduceLROnPlateau state with optional per-batch warmup)

Combined optionally with per-stage Rollout LR multipliers (`lr_scale`).
Deliberately has zero torch/numpy imports so FastAPI config validation and
unit tests run even in UI-only environments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel


class LRScheduleConfig(BaseModel):
    type: Literal["cosine", "constant", "plateau"] = "cosine"
    min_lr_ratio: float = 0.05
    warmup_epochs: float = 0.0
    stage_decay_mode: Literal["global", "per_stage"] = "global"
    use_stage_lr_scales: bool = False
    plateau_factor: float = 0.5
    plateau_patience: int = 2


def _clamp_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(lo, min(hi, f))


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        v = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def resolve_lr_schedule_config(raw: Any) -> LRScheduleConfig:
    """Validate and clamp raw LR schedule input into a safe LRScheduleConfig."""
    if raw is None:
        return LRScheduleConfig()
    if isinstance(raw, LRScheduleConfig):
        data = raw.model_dump()
    elif isinstance(raw, dict):
        data = raw
    else:
        return LRScheduleConfig()

    raw_type = data.get("type", "cosine")
    sched_type: Literal["cosine", "constant", "plateau"] = (
        raw_type if raw_type in ("cosine", "constant", "plateau") else "cosine"
    )
    raw_mode = data.get("stage_decay_mode", "global")
    stage_decay_mode: Literal["global", "per_stage"] = (
        raw_mode if raw_mode in ("global", "per_stage") else "global"
    )

    return LRScheduleConfig(
        type=sched_type,
        min_lr_ratio=_clamp_float(data.get("min_lr_ratio", 0.05), 0.05, 0.0, 1.0),
        warmup_epochs=_clamp_float(data.get("warmup_epochs", 0.0), 0.0, 0.0, 200.0),
        stage_decay_mode=stage_decay_mode,
        use_stage_lr_scales=bool(data.get("use_stage_lr_scales", False)),
        plateau_factor=_clamp_float(data.get("plateau_factor", 0.5), 0.5, 0.05, 0.95),
        plateau_patience=_clamp_int(data.get("plateau_patience", 2), 2, 1, 50),
    )


def resolve_rollout_schedule_with_stages(
    train_cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[int]]:
    """Resolve explicit rollout_schedule or legacy curriculum into (stages, per_epoch_k_list).

    Preserves `lr_scale` on each stage dict, clamped to [0.001, 10.0] with default 1.0.
    """
    rollout_curr = bool(train_cfg.get("rollout_curriculum", True))
    raw_sched = train_cfg.get("rollout_schedule")

    if rollout_curr and isinstance(raw_sched, list) and len(raw_sched) > 0:
        stages: list[dict[str, Any]] = []
        plan: list[int] = []
        for item in raw_sched:
            if not isinstance(item, dict):
                continue
            k = max(1, min(12, int(item.get("steps", 1))))
            ep = max(1, min(100, int(item.get("epochs", 1))))
            scale = _clamp_float(item.get("lr_scale", 1.0), 1.0, 0.001, 10.0)
            if len(plan) + ep > 200:
                ep = max(0, 200 - len(plan))
            if ep <= 0:
                break
            stages.append({"steps": k, "epochs": ep, "lr_scale": scale})
            plan.extend([k] * ep)
        if plan:
            return stages, plan

    epochs = max(1, min(200, int(train_cfg.get("epochs", 12))))
    if not rollout_curr or epochs < 4:
        return [{"steps": 1, "epochs": epochs, "lr_scale": 1.0}], [1] * epochs

    # Legacy 55% / 27% / 18% 1->2->4 curriculum converted to explicit stages
    plan = []
    for ep in range(1, epochs + 1):
        prog = ep / epochs
        if prog <= 0.55:
            plan.append(1)
        elif prog <= 0.82:
            plan.append(2)
        else:
            plan.append(4)
    stages = []
    for k in plan:
        if stages and stages[-1]["steps"] == k:
            stages[-1]["epochs"] += 1
        else:
            stages.append({"steps": k, "epochs": 1, "lr_scale": 1.0})
    return stages, plan


def build_stage_spans(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand stage list into contiguous [start_ep, end_ep) spans (0-indexed epochs)."""
    spans: list[dict[str, Any]] = []
    cur = 0
    for i, s in enumerate(stages):
        ep = max(1, int(s.get("epochs", 1)))
        k = max(1, int(s.get("steps", 1)))
        scale = _clamp_float(s.get("lr_scale", 1.0), 1.0, 0.001, 10.0)
        spans.append(
            {
                "stage_idx": i,
                "steps": k,
                "epochs": ep,
                "start_ep": cur,
                "end_ep": cur + ep,
                "lr_scale": scale,
            }
        )
        cur += ep
    if not spans:
        spans.append(
            {
                "stage_idx": 0,
                "steps": 1,
                "epochs": 1,
                "start_ep": 0,
                "end_ep": 1,
                "lr_scale": 1.0,
            }
        )
    return spans


@dataclass
class PlateauLRState:
    """Epoch-end ReduceLROnPlateau state driven by validation 1-step loss."""

    factor: float = 0.5
    patience: int = 2
    min_ratio: float = 0.05
    rel_eps: float = 1e-4
    multiplier: float = 1.0
    best: float | None = None
    bad_epochs: int = 0
    reductions: int = 0

    def step(self, metric: float) -> bool:
        """Update plateau tracker with latest validation loss; return True if LR reduced."""
        if not math.isfinite(metric):
            return False
        if self.best is None or metric < self.best * (1.0 - self.rel_eps):
            self.best = metric
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            new_mult = max(self.min_ratio, self.multiplier * self.factor)
            self.bad_epochs = 0
            if new_mult < self.multiplier - 1e-12:
                self.multiplier = new_mult
                self.reductions += 1
                return True
        return False


def compute_batch_lr(
    base_lr: float,
    cfg: LRScheduleConfig,
    stage_spans: list[dict[str, Any]],
    epoch_1idx: int,
    batch_idx: int,
    num_batches: int,
    plateau_mult: float = 1.0,
) -> float:
    """Compute learning rate for a given (epoch, batch) using continuous epoch progress."""
    safe_base = max(1e-8, float(base_lr))
    n_b = max(1, int(num_batches))
    bi = max(0, min(n_b - 1, int(batch_idx)))
    ep0 = max(0, int(epoch_1idx) - 1)

    spans = stage_spans if stage_spans else build_stage_spans([])
    total_epochs = max(1, sum(int(s["epochs"]) for s in spans))
    st = spans[-1]
    for s in spans:
        if s["start_ep"] <= ep0 < s["end_ep"]:
            st = s
            break

    stage_scale = float(st["lr_scale"]) if cfg.use_stage_lr_scales else 1.0
    t_decay = ep0 + (bi / n_b)
    t_warm = ep0 + ((bi + 1) / n_b)
    r = cfg.min_lr_ratio

    if cfg.type == "constant":
        w = min(cfg.warmup_epochs, float(total_epochs))
        mult = min(1.0, t_warm / w) if (w > 0.0 and t_decay < w) else 1.0
        return max(1e-10, safe_base * stage_scale * mult)

    if cfg.type == "plateau":
        w = min(cfg.warmup_epochs, float(total_epochs))
        warm_mult = min(1.0, t_warm / w) if (w > 0.0 and t_decay < w) else 1.0
        p_mult = max(r, float(plateau_mult))
        return max(1e-10, safe_base * stage_scale * p_mult * warm_mult)

    # cosine
    if cfg.stage_decay_mode == "per_stage" and len(spans) >= 2:
        horizon = float(st["epochs"])
        tl_decay = max(0.0, t_decay - st["start_ep"])
        tl_warm = max(0.0, t_warm - st["start_ep"])
        w = min(cfg.warmup_epochs, horizon) if st["stage_idx"] == 0 else 0.0
        if w > 0.0 and tl_decay < w:
            mult = min(1.0, tl_warm / w)
        else:
            u = min(1.0, max(0.0, (tl_decay - w) / max(1e-9, horizon - w)))
            mult = r + (1.0 - r) * 0.5 * (1.0 + math.cos(math.pi * u))
    else:
        horizon = float(total_epochs)
        w = min(cfg.warmup_epochs, horizon)
        if w > 0.0 and t_decay < w:
            mult = min(1.0, t_warm / w)
        else:
            u = min(1.0, max(0.0, (t_decay - w) / max(1e-9, horizon - w)))
            mult = r + (1.0 - r) * 0.5 * (1.0 + math.cos(math.pi * u))

    return max(1e-10, safe_base * stage_scale * mult)


def format_lr_compact(lr: float) -> str:
    """Format LR compactly (e.g. 1e-3, 3e-4, 0.05) matching frontend helper."""
    if not math.isfinite(lr) or lr == 0.0:
        return "0"
    abs_lr = abs(lr)
    if abs_lr < 0.01 or abs_lr >= 100.0:
        mantissa, exp = f"{lr:.2e}".split("e")
        m_clean = mantissa.rstrip("0").rstrip(".")
        e_int = int(exp)
        return f"{m_clean}e{e_int}"
    return f"{lr:.4g}"


def _format_num_clean(v: float) -> str:
    return f"{v:.3g}"


def summarize_lr_schedule(train_cfg: dict[str, Any] | None) -> str:
    """Build a concise human-readable LR schedule summary matching frontend summarizeLRSchedule."""
    tc = train_cfg or {}
    cfg = resolve_lr_schedule_config(tc.get("lr_schedule"))
    stages, _ = resolve_rollout_schedule_with_stages(tc)
    has_multi = len(stages) >= 2

    parts: list[str] = []
    if cfg.warmup_epochs > 0.0:
        parts.append(f"w={_format_num_clean(cfg.warmup_epochs)}ep")

    if cfg.type == "constant":
        base = f"固定 ({', '.join(parts)})" if parts else "固定"
    elif cfg.type == "plateau":
        p_parts = list(parts)
        p_parts.append(f"×{_format_num_clean(cfg.plateau_factor)}")
        p_parts.append(f"p={cfg.plateau_patience}")
        p_parts.append(f"min={_format_num_clean(cfg.min_lr_ratio)}×")
        base = f"Plateau ({', '.join(p_parts)})"
    else:
        c_parts: list[str] = []
        if cfg.stage_decay_mode == "per_stage" and has_multi:
            c_parts.append("stage")
        c_parts.extend(parts)
        c_parts.append(f"1→{_format_num_clean(cfg.min_lr_ratio)}×")
        base = f"Cosine ({', '.join(c_parts)})"

    if cfg.use_stage_lr_scales and has_multi:
        scales_str = "→".join(f"{_format_num_clean(float(s.get('lr_scale', 1.0)))}×" for s in stages)
        base = f"{base} · StageLR[{scales_str}]"

    return base
