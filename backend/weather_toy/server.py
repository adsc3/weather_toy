"""FastAPI server for AtmosToy Studio — Real ERA5 + PyTorch Training + Verification + UI fallback."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .graph.codegen import generate_pytorch_code
from .graph.schema import (
    LAT_SIZE,
    LON_SIZE,
    WB2_ZARR_URI,
    DatasetConfig,
    ModelIR,
    ValidationResult,
    get_resolution_spec,
    validate_and_infer,
)
from .train.loss_config import (
    BUILTIN_LOSS_PRESETS,
    LossConfig,
    resolve_loss_config,
    summarize_loss_config,
)
from .train.lr_schedule import (
    LRScheduleConfig,
    PlateauLRState,
    build_stage_spans,
    compute_batch_lr,
    resolve_lr_schedule_config,
    resolve_rollout_schedule_with_stages,
    summarize_lr_schedule,
)

PRESETS_DIR = Path(__file__).parent / "presets"
DEFAULT_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
APP_VERSION = "0.2.0"
_MAX_RETAINED_JOBS = 64

_DEFAULT_CORS_ORIGINS: list[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]


def _allowed_cors_origins() -> list[str]:
    """Return explicit CORS origins (localhost dev defaults + optional WEATHER_TOY_CORS_ORIGINS)."""
    origins = list(_DEFAULT_CORS_ORIGINS)
    extra = os.environ.get("WEATHER_TOY_CORS_ORIGINS", "").strip()
    if extra:
        for item in extra.split(","):
            origin = item.strip().rstrip("/")
            if origin and origin != "*" and origin not in origins:
                origins.append(origin)
    return origins


def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


NUMPY_AVAILABLE = _has_pkg("numpy")
TORCH_AVAILABLE = _has_pkg("torch") and NUMPY_AVAILABLE
XARRAY_AVAILABLE = NUMPY_AVAILABLE and _has_pkg("zarr") and _has_pkg("gcsfs") and _has_pkg("fsspec")


def _detect_device() -> str:
    if not TORCH_AVAILABLE:
        return "none"
    import torch

    if torch.cuda.is_available():
        return f"cuda ({torch.cuda.get_device_name(0)})"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_work_dir() -> Path:
    wd = Path(os.environ.get("WEATHER_TOY_WORK_DIR", "./workspace")).resolve()
    wd.mkdir(parents=True, exist_ok=True)
    return wd


def _safe_slug(raw: str, fallback: str = "item") -> str:
    stripped = (raw or "").strip()
    ascii_part = re.sub(r"[^a-zA-Z0-9_-]+", "_", stripped).strip("_").lower()
    if any(ord(ch) > 127 for ch in stripped):
        h = hashlib.sha1(stripped.encode("utf-8")).hexdigest()[:6]
        prefix = (ascii_part[:40] or fallback).rstrip("_")
        return f"{prefix}_{h}"
    return (ascii_part[:48] or fallback)


def _safe_child_path(root: Path, child: str, label: str = "id") -> Path:
    """Resolve `root / child` ensuring `child` is a single safe segment inside `root`."""
    raw = (child or "").strip()
    if not raw or raw in (".", "..") or "/" in raw or "\\" in raw or "\x00" in raw:
        raise HTTPException(status_code=400, detail=f"不正な {label} です: '{child}'")
    root_res = root.resolve()
    target = (root_res / raw).resolve()
    if not target.is_relative_to(root_res) or target == root_res:
        raise HTTPException(status_code=400, detail=f"不正な {label} です: '{child}'")
    return target


def _pack_id_for_config_lite(cfg: DatasetConfig) -> str:
    """NumPy-free replica of wb2_fetcher.pack_id_for_config for UI-only mode."""
    cleaned = [re.sub(r"[^a-z0-9_]+", "_", v.lower()).strip("_") for v in cfg.variables]
    vars_slug = "_".join(cleaned)
    if len(cleaned) > 5 or len(vars_slug) > 36:
        digest = hashlib.sha1(",".join(cfg.variables).encode("utf-8")).hexdigest()[:5]
        head = "_".join(cleaned[:3])
        vars_slug = f"{head}_plus{len(cleaned) - 3}v_{digest}"
    res = str(get_resolution_spec(cfg.resolution)["key"])
    prefix = "wb2" if res == "64x32" else f"wb2_{res}"
    return f"{prefix}_{vars_slug}_{cfg.start_year}_{cfg.end_year}_{cfg.step_hours}h"


def _enrich_run_meta_lite(m: dict[str, Any], include_ir: bool = False) -> dict[str, Any]:
    """Torch/NumPy-free run metadata enrichment matching trainer._enrich_run_meta."""
    out = dict(m) if include_ir else {k: v for k, v in m.items() if k != "ir"}
    tc = out.get("train_config") or {}
    if not out.get("loss_summary"):
        lcfg = resolve_loss_config(tc.get("loss_config"), str(tc.get("loss_type", "mse")))
        out["loss_summary"] = summarize_loss_config(lcfg)
    if not out.get("lr_summary"):
        out["lr_summary"] = summarize_lr_schedule(tc)
    out["run_name"] = str(out.get("run_name") or tc.get("run_name") or "").strip()
    if "run_note" not in out:
        out["run_note"] = str(tc.get("run_note", "") or "")
    out["folder"] = str(out.get("folder") or tc.get("folder") or "").strip()
    dc = out.get("dataset_config")
    if isinstance(dc, dict):
        try:
            parsed_dc = DatasetConfig.model_validate(dc)
            out["dataset_config"] = parsed_dc.model_copy(
                update={
                    "static_features": parsed_dc.resolved_static_features(),
                    "forcing_features": parsed_dc.resolved_forcing_features(),
                }
            ).model_dump()
        except Exception:
            pass
    return out


def _list_saved_runs_lite(work_dir: Path) -> list[dict[str, Any]]:
    runs_root = work_dir / "runs"
    if not runs_root.exists():
        return []
    out: list[dict[str, Any]] = []
    for d in sorted(runs_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        mf = d / "meta.json"
        if d.is_dir() and mf.exists():
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
                out.append(_enrich_run_meta_lite(m, include_ir=False))
            except Exception:
                continue
    return out


def _list_local_packs_lite(work_dir: Path) -> list[dict[str, Any]]:
    ds_root = work_dir / "datasets"
    if not ds_root.exists():
        return []
    packs: list[dict[str, Any]] = []
    for d in sorted(ds_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        mf = d / "manifest.json"
        if d.is_dir() and mf.exists():
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
                pid = m.get("pack_id") or m.get("pack_name") or d.name
                m["pack_id"] = pid
                rk = str(get_resolution_spec(m.get("resolution_key") or (m.get("config") or {}).get("resolution"))["key"])
                m["resolution_key"] = rk
                spec = get_resolution_spec(rk)
                m.setdefault("grid_shape", [int(spec["lat_size"]), int(spec["lon_size"])])
                m["has_arrays"] = False
                packs.append(m)
            except Exception:
                continue
    return packs


def _empty_cache_inventory(resolution: str | None = None) -> dict[str, Any]:
    active_key = str(get_resolution_spec(resolution)["key"]) if resolution else "64x32"
    by_res = {
        r: {
            "resolution": r,
            "static_cached": False,
            "entries": [],
            "var_years_map": {},
            "total_size_mb": 0.0,
        }
        for r in ("64x32", "128x64", "240x121")
    }
    return {
        "resolution": active_key,
        "static_cached": False,
        "entries": [],
        "var_years_map": {},
        "total_size_mb": 0.0,
        "all_resolutions_total_mb": 0.0,
        "by_resolution": by_res,
    }


def load_presets() -> list[ModelIR]:
    presets: list[ModelIR] = []
    order = ["tiny_unet.json", "tiny_vit.json", "tiny_gnn.json", "tiny_afno.json"]
    files = [PRESETS_DIR / name for name in order if (PRESETS_DIR / name).exists()]
    for f in sorted(PRESETS_DIR.glob("*.json")):
        if f not in files:
            files.append(f)
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        presets.append(ModelIR.model_validate(data))
    return presets


class GraphRequest(BaseModel):
    ir: ModelIR
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    batch_size: int = Field(default=32, ge=1, le=512)
    max_rollout_steps: int = Field(default=1, ge=1, le=24)
    vram_budget_gb: float | None = Field(default=None, gt=0.0, le=1024.0)


class CodegenResponse(BaseModel):
    code: str
    filename: str
    valid: bool
    errors: list[str] = Field(default_factory=list)


class DataEstimateResponse(BaseModel):
    zarr_uri: str
    resolution: str
    grid_shape: list[int]
    total_years: int
    train_years: int
    val_years: int
    test_years: int
    samples_total: int
    samples_train: int
    channels_prog: int
    channels_static: int
    channels_forcing: int
    size_fp32_mb: float
    size_fp16_mb: float
    ram_estimated_gb: float
    fits_colab_t4_ram: bool
    fits_local_16gb_ram: bool
    download_eta_sec: int
    cache_total_var_years: int = 0
    cache_hit_var_years: int = 0
    cache_missing_var_years: int = 0
    cache_missing_mb: float = 0.0
    cache_all_ready: bool = False
    cache_delta_eta_sec: int = 0
    cache_pack_exists: bool = False
    cache_missing_details: list[dict[str, Any]] = Field(default_factory=list)


class FetchRequest(BaseModel):
    dataset: DatasetConfig
    pack_name: str | None = None


class RolloutStage(BaseModel):
    steps: int = 1
    epochs: int = 4
    lr_scale: float = 1.0


class TrainConfig(BaseModel):
    epochs: int = 12
    batch_size: int = 32
    learning_rate: float = 3e-4
    lr_schedule: LRScheduleConfig | None = None
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    loss_type: Literal["mse", "huber", "mse_spectral", "mae", "composite", "custom"] = "mse"
    loss_config: LossConfig | None = None
    rollout_curriculum: bool = True
    rollout_schedule: list[RolloutStage] | None = None
    seed: int = 42
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    max_batches_per_epoch: int = 0
    eval_inits: int = 24
    run_name: str = ""
    run_note: str = ""
    folder: str = ""


class TrainStartRequest(BaseModel):
    ir: ModelIR
    dataset: DatasetConfig
    train: TrainConfig = Field(default_factory=TrainConfig)
    pack_id: str | None = None
    mode: Literal["auto", "real", "sim"] = "auto"


class ModelSaveRequest(BaseModel):
    ir: ModelIR
    model_id: str | None = None
    folder: str | None = None


class ModelPatchRequest(BaseModel):
    folder: str | None = None
    name: str | None = None
    description: str | None = None


class LossSaveRequest(BaseModel):
    name: str
    description: str = ""
    loss_config: LossConfig
    loss_id: str | None = None


class LossDryRunRequest(BaseModel):
    loss_config: LossConfig
    variables: list[str] = Field(default_factory=lambda: ["Z500"])
    resolution: str = "64x32"


class RunPatchRequest(BaseModel):
    run_name: str | None = None
    run_note: str | None = None
    folder: str | None = None


class VerifyRerunRequest(BaseModel):
    max_inits: int = Field(default=32, ge=1, le=200)
    max_lead_hours: int = Field(default=120, ge=6, le=720)


class VerifyCaseRequest(BaseModel):
    init_idx: int = Field(ge=0)
    init_time: str | None = None
    variable: str = "Z500"
    max_lead_hours: int = Field(default=120, ge=6, le=720)
    perturbations: list[dict[str, float]] = Field(default_factory=list)


# In-memory job registries
_RUNS: dict[str, dict[str, Any]] = {}
_TRAIN_LOCK = threading.Lock()
_FETCH_JOBS: dict[str, dict[str, Any]] = {}
_FETCH_LOCK = threading.Lock()


def _prune_finished_runs() -> None:
    """Keep memory bounded by pruning oldest completed/sim entries when registry exceeds limit (caller holds _TRAIN_LOCK)."""
    if len(_RUNS) <= _MAX_RETAINED_JOBS:
        return
    removable = [
        rid
        for rid, entry in _RUNS.items()
        if entry.get("mode") != "real" or entry["job"].done
    ]
    overflow = len(_RUNS) - _MAX_RETAINED_JOBS
    for rid in removable[:overflow]:
        _RUNS.pop(rid, None)


def _prune_finished_fetch_jobs() -> None:
    """Keep fetch job history bounded (caller holds _FETCH_LOCK)."""
    if len(_FETCH_JOBS) <= _MAX_RETAINED_JOBS:
        return
    removable = [jid for jid, job in _FETCH_JOBS.items() if job.get("status") != "running"]
    overflow = len(_FETCH_JOBS) - _MAX_RETAINED_JOBS
    for jid in removable[:overflow]:
        _FETCH_JOBS.pop(jid, None)


def _estimate_data(cfg: DatasetConfig, work_dir: Path | None = None) -> DataEstimateResponse:
    spec = get_resolution_spec(cfg.resolution)
    lat_size = int(spec["lat_size"])
    lon_size = int(spec["lon_size"])
    total_years = max(1, cfg.end_year - cfg.start_year + 1)
    train_end = min(max(cfg.start_year, cfg.train_end_year), cfg.end_year)
    val_year = min(
        max(train_end + 1 if train_end < cfg.end_year else train_end, cfg.val_year),
        cfg.end_year,
    )
    train_years = max(1, train_end - cfg.start_year + 1)
    val_years = 1 if (val_year > train_end and val_year <= cfg.end_year) else 0
    test_years = max(0, cfg.end_year - val_year)

    steps_per_year = 365 * (24 // cfg.step_hours)
    samples_total = total_years * steps_per_year
    samples_train = train_years * steps_per_year
    c_prog = max(1, len(cfg.variables))
    c_static = cfg.static_channel_count()
    c_forcing = cfg.forcing_channel_count()

    bytes_fp32 = samples_total * lat_size * lon_size * c_prog * 4
    size_fp32_mb = round(bytes_fp32 / (1024**2), 1)
    size_fp16_mb = round(size_fp32_mb * 0.5, 1)
    ram_gb = round((size_fp32_mb * 1.35) / 1024.0 + 1.2, 2)
    dl_eta = max(6, int(size_fp32_mb * 0.085))

    cache_fields: dict[str, Any] = {}
    if NUMPY_AVAILABLE and work_dir is not None and cfg.variables:
        try:
            from .data.era5_cache import inspect_cache_plan

            plan = inspect_cache_plan(cfg, work_dir)
            cache_fields = {
                "cache_total_var_years": plan["total_var_years"],
                "cache_hit_var_years": plan["hit_var_years"],
                "cache_missing_var_years": plan["missing_var_years"],
                "cache_missing_mb": plan["missing_mb"],
                "cache_all_ready": plan["all_ready"],
                "cache_delta_eta_sec": plan["delta_eta_sec"],
                "cache_pack_exists": plan["pack_exists"],
                "cache_missing_details": plan["missing_details"],
            }
        except Exception:
            cache_fields = {}

    return DataEstimateResponse(
        zarr_uri=str(spec["zarr_uri"]),
        resolution=str(spec["label"]),
        grid_shape=[lat_size, lon_size],
        total_years=total_years,
        train_years=train_years,
        val_years=val_years,
        test_years=test_years,
        samples_total=samples_total,
        samples_train=samples_train,
        channels_prog=c_prog,
        channels_static=c_static,
        channels_forcing=c_forcing,
        size_fp32_mb=size_fp32_mb,
        size_fp16_mb=size_fp16_mb,
        ram_estimated_gb=ram_gb,
        fits_colab_t4_ram=ram_gb <= 11.5,
        fits_local_16gb_ram=ram_gb <= 14.5,
        download_eta_sec=dl_eta,
        **cache_fields,
    )


def _compute_sim_profile(
    val: ValidationResult, dataset: DatasetConfig, train: TrainConfig
) -> dict[str, Any]:
    is_post_ln = val.ln_style == "post"
    is_direct = val.head_mode == "direct" or not val.has_global_skip
    has_zero_pad = "zero" in val.pad_modes
    has_cyl_only = ("cylindrical" in val.pad_modes) and ("spherical" not in val.pad_modes)

    skill_factor = 1.0
    if "T850" in dataset.variables:
        skill_factor -= 0.08
    if ("U500" in dataset.variables) and ("V500" in dataset.variables):
        skill_factor -= 0.11
    if dataset.history_steps == 2:
        skill_factor -= 0.07
    lcfg = resolve_loss_config(train.loss_config, train.loss_type)
    if dataset.static_channel_count() > 0:
        skill_factor -= 0.02
    if "toa_solar" in dataset.resolved_forcing_features():
        skill_factor -= 0.015
    if len(dataset.variables) >= 5:
        skill_factor -= 0.03
    if train.rollout_curriculum:
        skill_factor -= 0.08
    if lcfg.spectral_weight > 0 or lcfg.gradient_weight > 0:
        skill_factor -= 0.04
    elif lcfg.huber_weight > 0:
        skill_factor -= 0.01
    if is_post_ln:
        skill_factor += 0.18
    if is_direct:
        skill_factor += 0.34
    if has_zero_pad:
        skill_factor += 0.14
    elif has_cyl_only:
        skill_factor += 0.03

    skill_factor = max(0.58, min(1.65, skill_factor))
    blur_factor = max(
        0.35,
        min(
            1.15,
            1.0
            - (0.28 if (lcfg.spectral_weight > 0 or lcfg.gradient_weight > 0 or lcfg.activity_weight > 0) else 0.0)
            - (0.16 if train.rollout_curriculum else 0.0)
            + (0.15 if is_direct else 0.0),
        ),
    )
    return {
        "skill_factor": skill_factor,
        "blur_factor": blur_factor,
        "seam_penalty": 0.85 if has_zero_pad else (0.18 if has_cyl_only else 0.0),
        "unstable_post_ln": is_post_ln,
        "is_direct": is_direct,
    }


def _sim_lead_metrics(profile: dict[str, Any], progress: float) -> dict[str, Any]:
    lead_hours = list(range(6, 126, 6))
    sf = profile["skill_factor"]
    conv = 1.0 - math.exp(-3.4 * max(0.03, progress))
    # Z500 height (meters) realistic scale: ~20m at 6h -> ~95m at 120h (climatology ~105m)
    persistence_rmse = [round(22 + 48 * (1 - math.exp(-h / 42.0)) + 0.38 * h, 1) for h in lead_hours]
    climatology_rmse = [104.0 for _ in lead_hours]
    persistence_acc = [round(max(0.08, math.exp(-h / 54.0)), 3) for h in lead_hours]

    model_rmse: list[float] = []
    model_acc: list[float] = []
    for h in lead_hours:
        t = h / 24.0
        base = 11.5 * sf * (1.0 + 0.98 * (t**1.18))
        val_r = min(160.0, max(7.0, base + (92.0 - base) * (1.0 - conv)))
        model_rmse.append(round(val_r, 1))
        acc = 1.0 - 0.5 * (val_r / 84.0) ** 2
        model_acc.append(round(max(-0.1, min(0.99, acc)), 3))

    wavenumbers = list(range(1, 32))
    truth_spec: list[float] = []
    pred_spec: list[float] = []
    bf = profile["blur_factor"]
    for k in wavenumbers:
        tp = 1.0e5 * (k**-2.55) * (1.0 if k <= 12 else math.exp(-(k - 12) / 14.0))
        damp = math.exp(-((k / 13.5) ** 1.7) * bf) * (0.45 + 0.55 * conv)
        if profile["seam_penalty"] > 0.5 and k > 18:
            damp += 0.18 * profile["seam_penalty"] * (k / 31.0)
        truth_spec.append(round(tp, 2))
        pred_spec.append(round(tp * max(0.03, damp), 2))

    return {
        "lead_hours": lead_hours,
        "model_rmse": model_rmse,
        "persistence_rmse": persistence_rmse,
        "climatology_rmse": climatology_rmse,
        "model_acc": model_acc,
        "persistence_acc": persistence_acc,
        "wavenumbers": wavenumbers,
        "truth_spectrum": truth_spec,
        "pred_spectrum": pred_spec,
        "seam_penalty": profile["seam_penalty"],
        "blur_factor": round(bf, 2),
    }


def create_app() -> FastAPI:
    app = FastAPI(title="AtmosToy Studio API", version=APP_VERSION)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_cors_origins(),
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    def _detect_gpu_vram_gb() -> tuple[float | None, float | None]:
        if not TORCH_AVAILABLE:
            return None, None
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                total_gb = round(props.total_memory / (1024**3), 2)
                free_gb: float | None = None
                try:
                    free_b, total_b = torch.cuda.mem_get_info(0)
                    total_gb = round(total_b / (1024**3), 2)
                    # Add PyTorch's own cached-but-reusable reserved memory so post-run free isn't understated
                    reserved_b = torch.cuda.memory_reserved(0) - torch.cuda.memory_allocated(0)
                    eff_free_b = min(total_b, free_b + max(0, reserved_b))
                    free_gb = round(eff_free_b / (1024**3), 2)
                except Exception:
                    free_gb = None
                return total_gb, free_gb
            if hasattr(torch, "mps") and hasattr(torch.mps, "recommended_max_memory"):
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    rec = torch.mps.recommended_max_memory()
                    if rec > 0:
                        return round(rec / (1024**3), 2), None
        except Exception:
            pass
        return None, None

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        dev = _detect_device()
        gpu_name = None
        amp_dtype = "fp32"
        if dev.startswith("cuda") and TORCH_AVAILABLE:
            try:
                import torch

                gpu_name = torch.cuda.get_device_name(0)
                amp_dtype = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
            except Exception:
                gpu_name = "CUDA GPU"
                amp_dtype = "fp16"
        vram_total_gb, vram_free_gb = _detect_gpu_vram_gb()
        return {
            "status": "ok",
            "mode": "real-ml" if (TORCH_AVAILABLE and XARRAY_AVAILABLE) else "ui-sandbox",
            "version": APP_VERSION,
            "work_dir": str(get_work_dir()),
            "torch_available": TORCH_AVAILABLE,
            "xarray_available": XARRAY_AVAILABLE,
            "device": dev,
            "gpu_name": gpu_name,
            "gpu_vram_total_gb": vram_total_gb,
            "gpu_vram_free_gb": vram_free_gb,
            "amp_dtype": amp_dtype,
        }

    @app.get("/api/presets")
    def get_presets() -> list[dict[str, Any]]:
        return [p.model_dump() for p in load_presets()]

    @app.post("/api/graph/validate", response_model=ValidationResult)
    def api_validate(req: GraphRequest) -> ValidationResult:
        budget = req.vram_budget_gb
        if budget is None:
            budget, _ = _detect_gpu_vram_gb()
        return validate_and_infer(
            req.ir,
            req.dataset,
            batch_size=req.batch_size,
            max_rollout_steps=req.max_rollout_steps,
            vram_budget_gb=budget,
        )

    @app.post("/api/graph/dry-run")
    def api_dry_run(req: GraphRequest) -> dict[str, Any]:
        val = validate_and_infer(req.ir, req.dataset)
        if not val.valid:
            raise HTTPException(status_code=400, detail={"errors": val.errors})
        if not TORCH_AVAILABLE:
            return {"torch_verified": False, "message": "PyTorch が未インストールのため静的検証のみ実行しました。"}
        from .graph.compiler import real_dry_run

        return real_dry_run(req.ir, req.dataset)

    @app.post("/api/graph/codegen", response_model=CodegenResponse)
    def api_codegen(req: GraphRequest) -> CodegenResponse:
        val = validate_and_infer(req.ir, req.dataset)
        code = generate_pytorch_code(req.ir, req.dataset)
        fname = f"{_safe_slug(req.ir.name, fallback='model')}_model.py"
        return CodegenResponse(code=code, filename=fname, valid=val.valid, errors=val.errors)

    # =================== DATA STUDIO ENDPOINTS ===================
    @app.post("/api/data/estimate", response_model=DataEstimateResponse)
    def api_data_estimate(cfg: DatasetConfig) -> DataEstimateResponse:
        return _estimate_data(cfg, get_work_dir())

    @app.get("/api/data/datasets")
    def api_list_datasets() -> list[dict[str, Any]]:
        work_dir = get_work_dir()
        if not NUMPY_AVAILABLE:
            return _list_local_packs_lite(work_dir)
        from .data.wb2_fetcher import list_local_packs

        return list_local_packs(work_dir)

    @app.delete("/api/data/datasets/{pack_id}")
    def api_delete_dataset(pack_id: str) -> dict[str, Any]:
        work_dir = get_work_dir()
        ds_dir = _safe_child_path(work_dir / "datasets", pack_id, label="pack_id")
        if not ds_dir.exists() or not ds_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"データパック '{pack_id}' が見つかりません。")
        # Guard against deleting packs referenced by saved runs
        runs_dir = work_dir / "runs"
        refs: list[str] = []
        if runs_dir.exists():
            for rd in runs_dir.iterdir():
                mp = rd / "meta.json"
                if rd.is_dir() and mp.exists():
                    try:
                        m = json.loads(mp.read_text(encoding="utf-8"))
                        if m.get("pack_id") == pack_id:
                            refs.append(str(m.get("run_name") or rd.name))
                    except Exception:
                        continue
        if refs:
            raise HTTPException(
                status_code=409,
                detail=f"保存済み実験（{', '.join(refs[:3])}{' 他' if len(refs) > 3 else ''}）で参照されているため削除できません。",
            )
        shutil.rmtree(ds_dir)
        return {"status": "deleted", "pack_id": pack_id}

    @app.get("/api/data/cache")
    def api_get_data_cache(resolution: str | None = Query(None)) -> dict[str, Any]:
        if not NUMPY_AVAILABLE:
            return _empty_cache_inventory(resolution)
        from .data.era5_cache import get_cache_inventory

        return get_cache_inventory(get_work_dir(), resolution=resolution)

    @app.delete("/api/data/cache")
    def api_delete_data_cache(
        cache_id: str | None = Query(None),
        force: bool = Query(False),
        resolution: str | None = Query(None),
    ) -> dict[str, Any]:
        if cache_id is not None:
            _safe_child_path(get_work_dir() / "era5_cache" / "vars", cache_id, label="cache_id")
        if not NUMPY_AVAILABLE:
            raise HTTPException(
                status_code=503,
                detail="numpy が未インストールのためキャッシュ操作を実行できません。",
            )
        from .data.era5_cache import clear_cache_entries

        try:
            return clear_cache_entries(
                get_work_dir(), cache_id=cache_id, force=force, resolution=resolution
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/data/catalog")
    def api_data_catalog(probe: bool = Query(False)) -> dict[str, Any]:
        if not NUMPY_AVAILABLE:
            raise HTTPException(
                status_code=503,
                detail="numpy / zarr が未インストールです。`pip install -e '.[ml]'` で導入してください。",
            )
        from .data.wb2_fetcher import get_variable_catalog

        return get_variable_catalog(probe_zarr=probe)

    @app.post("/api/data/fetch-real")
    def api_fetch_real(req: FetchRequest) -> dict[str, Any]:
        if not NUMPY_AVAILABLE:
            raise HTTPException(
                status_code=503,
                detail="numpy / zarr / gcsfs が未インストールです。`pip install -e '.[ml]'` で導入してください。",
            )
        from .data.era5_cache import inspect_cache_plan
        from .data.wb2_fetcher import fetch_wb2_pack, pack_id_for_config, resolve_var_spec

        try:
            for vkey in req.dataset.variables:
                resolve_var_spec(vkey)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        work_dir = get_work_dir()
        plan = inspect_cache_plan(req.dataset, work_dir)
        if not XARRAY_AVAILABLE and not plan["all_ready"]:
            raise HTTPException(
                status_code=503,
                detail="xarray / zarr / gcsfs が未インストールです。`pip install -e '.[ml]'` で導入してください。",
            )

        target_pack_id = req.pack_name or pack_id_for_config(req.dataset)
        _safe_child_path(work_dir / "datasets", target_pack_id, label="pack_name")

        with _FETCH_LOCK:
            _prune_finished_fetch_jobs()
            for existing in _FETCH_JOBS.values():
                if existing.get("status") == "running":
                    if existing.get("pack_id") == target_pack_id:
                        return {
                            "job_id": existing["job_id"],
                            "pack_id": target_pack_id,
                            "status": "running",
                            "already_running": True,
                        }
                    raise HTTPException(
                        status_code=409,
                        detail=f"別のデータパック '{existing.get('pack_id')}' を取得中です。完了後に実行してください。",
                    )

            job_id = uuid.uuid4().hex[:10]
            job: dict[str, Any] = {
                "job_id": job_id,
                "pack_id": target_pack_id,
                "status": "running",
                "pct": 1,
                "message": (
                    "ローカルキャッシュからパックを組み立て中..."
                    if plan["all_ready"]
                    else "WeatherBench 2 GCS 差分取得ジョブを開始しています..."
                ),
                "manifest": None,
                "error": None,
            }
            _FETCH_JOBS[job_id] = job

        def _update_job(**kwargs: Any) -> None:
            with _FETCH_LOCK:
                job.update(kwargs)

        def worker() -> None:
            try:
                manifest = fetch_wb2_pack(
                    req.dataset,
                    work_dir,
                    pack_name=target_pack_id,
                    progress_cb=lambda pct, msg: _update_job(pct=pct, message=msg),
                )
                _update_job(status="done", pct=100, manifest=manifest)
            except Exception as exc:
                _update_job(status="error", error=f"{type(exc).__name__}: {exc}")

        threading.Thread(target=worker, daemon=True).start()
        return {"job_id": job_id, "pack_id": target_pack_id, "status": "running", "already_running": False}

    @app.get("/api/data/fetch-active")
    def api_fetch_active() -> list[dict[str, Any]]:
        with _FETCH_LOCK:
            return [dict(j) for j in _FETCH_JOBS.values() if j.get("status") == "running"]

    @app.get("/api/data/fetch-status/{job_id}")
    def api_fetch_status(job_id: str) -> dict[str, Any]:
        with _FETCH_LOCK:
            job = _FETCH_JOBS.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="fetch job not found")
            return dict(job)

    @app.get("/api/data/datasets/{pack_id}/sample")
    def api_dataset_sample(
        pack_id: str,
        index: int = Query(0, ge=0),
        variable: str = Query("Z500"),
    ) -> dict[str, Any]:
        work_dir = get_work_dir()
        _safe_child_path(work_dir / "datasets", pack_id, label="pack_id")
        if not NUMPY_AVAILABLE:
            raise HTTPException(status_code=503, detail="numpy が未インストールのためサンプルを読み込めません。")
        from .data.wb2_fetcher import load_sample_field

        try:
            return load_sample_field(work_dir, pack_id, index, variable)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/data/fetch-demo")
    def api_data_fetch_demo(req: FetchRequest) -> dict[str, Any]:
        work_dir = get_work_dir()
        est = _estimate_data(req.dataset, work_dir)
        pack_name = req.pack_name or _pack_id_for_config_lite(req.dataset)
        ds_dir = _safe_child_path(work_dir / "datasets", pack_name, label="pack_name")
        ds_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "pack_id": pack_name,
            "mode": "demo-manifest",
            "resolution_key": req.dataset.resolution,
            "source_zarr": est.zarr_uri,
            "variables": req.dataset.variables,
            "config": req.dataset.model_dump(),
            "estimate": est.model_dump(),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (ds_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {"status": "ready", "manifest": manifest, "path": str(ds_dir / "manifest.json")}

    # =================== TRAINING ENDPOINTS ===================
    @app.post("/api/train/start")
    def api_train_start(req: TrainStartRequest) -> dict[str, Any]:
        work_dir = get_work_dir()
        use_real = False
        chosen_pack = req.pack_id

        if chosen_pack:
            _safe_child_path(work_dir / "datasets", chosen_pack, label="pack_id")

        if req.mode != "sim" and TORCH_AVAILABLE and chosen_pack:
            from .data.era5_cache import pack_has_arrays

            if pack_has_arrays(work_dir, chosen_pack):
                use_real = True

        # Align dataset config with pack variables and resolution before validating
        ds_cfg = req.dataset
        if use_real and chosen_pack:
            from .data.era5_cache import manifest_resolution_key

            pack_dir = _safe_child_path(work_dir / "datasets", chosen_pack, label="pack_id")
            mf = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
            ds_cfg = req.dataset.model_copy(
                update={
                    "variables": mf["variables"],
                    "step_hours": int(mf["config"]["step_hours"]),
                    "resolution": manifest_resolution_key(mf),
                }
            )

        val = validate_and_infer(req.ir, ds_cfg)
        if not val.valid:
            raise HTTPException(status_code=400, detail={"errors": val.errors})

        run_slug = _safe_slug(req.ir.name, fallback="run")[:16]
        run_id = f"{run_slug}_{uuid.uuid4().hex[:6]}"

        if use_real and chosen_pack:
            from .train.trainer import RealTrainingJob

            with _TRAIN_LOCK:
                _prune_finished_runs()
                for existing_id, existing_entry in _RUNS.items():
                    if existing_entry.get("mode") == "real" and not existing_entry["job"].done:
                        raise HTTPException(
                            status_code=409,
                            detail=f"別の学習ジョブ '{existing_id}' が実行中です。停止または完了後に開始してください。",
                        )

                job = RealTrainingJob(
                    run_id=run_id,
                    work_dir=work_dir,
                    pack_id=chosen_pack,
                    ir=req.ir,
                    dataset_cfg=ds_cfg,
                    train_cfg=req.train.model_dump(),
                )
                _RUNS[run_id] = {"mode": "real", "job": job}
                job.start()

            return {
                "run_id": run_id,
                "mode": "real-pytorch",
                "pack_id": chosen_pack,
                "device": _detect_device(),
                "total_params": val.total_params,
            }

        profile = _compute_sim_profile(val, ds_cfg, req.train)
        with _TRAIN_LOCK:
            _prune_finished_runs()
            _RUNS[run_id] = {
                "mode": "sim",
                "run_id": run_id,
                "ir_name": req.ir.name,
                "dataset": ds_cfg,
                "train": req.train,
                "profile": profile,
            }
        return {
            "run_id": run_id,
            "mode": "sim",
            "profile": profile,
            "total_params": val.total_params,
        }

    @app.get("/api/train/active")
    def api_train_active() -> dict[str, Any]:
        with _TRAIN_LOCK:
            for entry in _RUNS.values():
                if entry.get("mode") == "real" and not entry["job"].done:
                    return {"active": True, "job": entry["job"].snapshot()}
        return {"active": False, "job": None}

    @app.post("/api/train/stop/{run_id}")
    def api_train_stop(run_id: str) -> dict[str, Any]:
        with _TRAIN_LOCK:
            entry = _RUNS.get(run_id)
        if entry and entry.get("mode") == "real":
            entry["job"].stop()
            return {"status": "stopping", "run_id": run_id}
        return {"status": "ok", "run_id": run_id}

    @app.get("/api/train/stream/{run_id}")
    async def api_train_stream(run_id: str, after: int = 0) -> StreamingResponse:
        with _TRAIN_LOCK:
            entry = _RUNS.get(run_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="run_id not found")

        if entry["mode"] == "real":
            job = entry["job"]

            async def real_gen():
                cursor = max(0, after)
                last_sent = time.monotonic()
                while True:
                    batch, next_cursor, is_done = job.get_events_since(cursor)
                    cursor = next_cursor
                    terminal = False
                    for ev in batch:
                        yield f"data: {json.dumps(ev)}\n\n"
                        last_sent = time.monotonic()
                        if ev.get("type") in ("done", "error"):
                            terminal = True
                            break
                    if terminal:
                        break
                    if is_done:
                        # Drain any final event emitted right as done flipped
                        tail, cursor, _ = job.get_events_since(cursor)
                        for ev in tail:
                            yield f"data: {json.dumps(ev)}\n\n"
                        break
                    if time.monotonic() - last_sent >= 15.0:
                        yield ": keepalive\n\n"
                        last_sent = time.monotonic()
                    await asyncio.sleep(0.15)

            return StreamingResponse(
                real_gen(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        # Simulated fallback stream
        train_cfg: TrainConfig = entry["train"]
        profile: dict[str, Any] = entry["profile"]
        stages, epoch_plan = resolve_rollout_schedule_with_stages(train_cfg.model_dump())
        stage_spans = build_stage_spans(stages)
        lr_cfg = resolve_lr_schedule_config(train_cfg.lr_schedule)
        plateau_state = PlateauLRState(
            factor=lr_cfg.plateau_factor,
            patience=lr_cfg.plateau_patience,
            min_ratio=lr_cfg.min_lr_ratio,
        )
        base_lr = max(1e-8, float(train_cfg.learning_rate))
        total_epochs = max(1, min(60, len(epoch_plan)))
        sim_batches = 20

        async def sim_gen():
            yield f"data: {json.dumps({'type': 'start', 'mode': 'sim', 'run_id': run_id, 'total_epochs': total_epochs, 'profile': profile})}\n\n"
            sf = profile["skill_factor"]
            unstable = profile["unstable_post_ln"]
            for ep in range(1, total_epochs + 1):
                prog = ep / total_epochs
                k_roll = epoch_plan[ep - 1]
                lr_start = compute_batch_lr(
                    base_lr, lr_cfg, stage_spans, ep, 0, sim_batches, plateau_mult=plateau_state.multiplier
                )
                lr_end = compute_batch_lr(
                    base_lr,
                    lr_cfg,
                    stage_spans,
                    ep,
                    sim_batches - 1,
                    sim_batches,
                    plateau_mult=plateau_state.multiplier,
                )
                raw_tr = 0.095 * sf + 0.92 * math.exp(-3.6 * prog)
                raw_va = 0.118 * sf + 0.96 * math.exp(-3.1 * prog) + 0.015 * (prog**2)
                if unstable and ep <= max(4, total_epochs // 3):
                    sp = 0.28 * abs(math.sin(ep * 1.9))
                    raw_tr += sp
                    raw_va += sp * 1.25
                if lr_cfg.type == "plateau" and ep > lr_cfg.warmup_epochs:
                    plateau_state.step(raw_va)
                stage = f"{k_roll}-step ({k_roll * entry['dataset'].step_hours}h)"
                metrics = _sim_lead_metrics(profile, prog)
                payload = {
                    "type": "epoch",
                    "mode": "sim",
                    "epoch": ep,
                    "total_epochs": total_epochs,
                    "rollout_steps": k_roll,
                    "progress": round(prog, 3),
                    "stage": stage,
                    "train_loss": round(raw_tr, 4),
                    "val_loss": round(raw_va, 4),
                    "lr": float(f"{lr_end:.6g}"),
                    "lr_start": float(f"{lr_start:.6g}"),
                    "rmse_72h": metrics["model_rmse"][11],
                    "acc_72h": metrics["model_acc"][11],
                    "metrics": metrics,
                }
                yield f"data: {json.dumps(payload)}\n\n"
                await asyncio.sleep(0.16)
            final_metrics = _sim_lead_metrics(profile, 1.0)
            yield f"data: {json.dumps({'type': 'done', 'mode': 'sim', 'run_id': run_id, 'metrics': final_metrics})}\n\n"

        return StreamingResponse(
            sim_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # =================== CUSTOM MODEL LIBRARY ENDPOINTS ===================
    @app.get("/api/models")
    def api_list_models() -> list[dict[str, Any]]:
        models_dir = get_work_dir() / "models"
        if not models_dir.exists():
            return []
        out: list[dict[str, Any]] = []
        for f in sorted(models_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                raw = json.loads(f.read_text(encoding="utf-8"))
                ir_obj = ModelIR.model_validate(raw.get("ir", raw))
                out.append(
                    {
                        "id": raw.get("id", f.stem),
                        "folder": str(raw.get("folder", "") or "").strip(),
                        "updated_at": raw.get("updated_at", ""),
                        "ir": ir_obj.model_dump(),
                    }
                )
            except Exception:
                continue
        return out

    @app.post("/api/models")
    def api_save_model(req: ModelSaveRequest) -> dict[str, Any]:
        models_dir = get_work_dir() / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        model_id = _safe_slug(req.model_id or req.ir.name, fallback="custom_model")
        target = models_dir / f"{model_id}.json"
        existing_folder = ""
        if target.exists():
            try:
                existing_folder = str(json.loads(target.read_text(encoding="utf-8")).get("folder", "") or "").strip()
            except Exception:
                existing_folder = ""
        folder = existing_folder if req.folder is None else req.folder.strip()[:48]
        record = {
            "id": model_id,
            "folder": folder,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ir": req.ir.model_dump(),
        }
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return record

    @app.patch("/api/models/{model_id}")
    def api_patch_model(model_id: str, req: ModelPatchRequest) -> dict[str, Any]:
        safe_id = _safe_slug(model_id, fallback="")
        target = get_work_dir() / "models" / f"{safe_id}.json"
        if not safe_id or not target.exists():
            raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
        raw = json.loads(target.read_text(encoding="utf-8"))
        if req.folder is not None:
            raw["folder"] = req.folder.strip()[:48]
        if isinstance(raw.get("ir"), dict):
            if req.name is not None and req.name.strip():
                raw["ir"]["name"] = req.name.strip()
            if req.description is not None:
                raw["ir"]["description"] = req.description.strip()
        raw["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        target.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "id": raw.get("id", safe_id),
            "folder": str(raw.get("folder", "") or "").strip(),
            "updated_at": raw.get("updated_at", ""),
            "ir": ModelIR.model_validate(raw.get("ir", raw)).model_dump(),
        }

    @app.delete("/api/models/{model_id}")
    def api_delete_model(model_id: str) -> dict[str, Any]:
        safe_id = _safe_slug(model_id, fallback="")
        target = get_work_dir() / "models" / f"{safe_id}.json"
        if not safe_id or not target.exists():
            raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
        target.unlink()
        return {"deleted": safe_id}

    # =================== CUSTOM LOSS LIBRARY & DRY-RUN ENDPOINTS ===================
    @app.get("/api/losses")
    def api_list_losses() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = list(BUILTIN_LOSS_PRESETS)
        losses_dir = get_work_dir() / "losses"
        if losses_dir.exists():
            for f in sorted(losses_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    raw = json.loads(f.read_text(encoding="utf-8"))
                    cfg = LossConfig.model_validate(raw["loss_config"])
                    out.append(
                        {
                            "id": raw.get("id", f.stem),
                            "name": raw.get("name", f.stem),
                            "description": raw.get("description", ""),
                            "builtin": False,
                            "updated_at": raw.get("updated_at", ""),
                            "loss_config": cfg.model_dump(),
                        }
                    )
                except Exception:
                    continue
        return out

    @app.post("/api/losses")
    def api_save_loss(req: LossSaveRequest) -> dict[str, Any]:
        losses_dir = get_work_dir() / "losses"
        losses_dir.mkdir(parents=True, exist_ok=True)
        loss_id = _safe_slug(req.loss_id or req.name, fallback="custom_loss")
        record = {
            "id": loss_id,
            "name": req.name.strip() or loss_id,
            "description": req.description.strip(),
            "builtin": False,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "loss_config": req.loss_config.model_dump(),
        }
        (losses_dir / f"{loss_id}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return record

    @app.delete("/api/losses/{loss_id}")
    def api_delete_loss(loss_id: str) -> dict[str, Any]:
        safe_id = _safe_slug(loss_id, fallback="")
        target = get_work_dir() / "losses" / f"{safe_id}.json"
        if not safe_id or not target.exists():
            raise HTTPException(status_code=404, detail=f"Loss '{loss_id}' not found")
        target.unlink()
        return {"deleted": safe_id}

    @app.post("/api/losses/dry-run")
    def api_loss_dry_run(req: LossDryRunRequest) -> dict[str, Any]:
        if not TORCH_AVAILABLE:
            return {"ok": False, "error": "PyTorch が未インストールのため Loss Dry-Run を実行できません。"}
        from .train.losses import dry_run_loss

        return dry_run_loss(req.loss_config, req.variables, resolution=req.resolution)

    # =================== FORECAST VERIFICATION ENDPOINTS ===================
    @app.get("/api/verify/runs")
    def api_verify_list_runs() -> list[dict[str, Any]]:
        work_dir = get_work_dir()
        if not TORCH_AVAILABLE:
            return _list_saved_runs_lite(work_dir)
        from .train.trainer import list_saved_runs

        return list_saved_runs(work_dir)

    @app.get("/api/verify/runs/{run_id}")
    def api_verify_get_run(run_id: str) -> dict[str, Any]:
        run_dir = _safe_child_path(get_work_dir() / "runs", run_id, label="run_id")
        mf = run_dir / "meta.json"
        vf = run_dir / "verification.json"
        if not mf.exists() or not vf.exists():
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        meta = json.loads(mf.read_text(encoding="utf-8"))
        ver = json.loads(vf.read_text(encoding="utf-8"))
        # Include full IR & configs on single-run detail so UI can inspect and restore into Model Editor / Train
        return {"meta": _enrich_run_meta_lite(meta, include_ir=True), "verification": ver}

    @app.patch("/api/verify/runs/{run_id}")
    def api_verify_patch_run(run_id: str, req: RunPatchRequest) -> dict[str, Any]:
        run_dir = _safe_child_path(get_work_dir() / "runs", run_id, label="run_id")
        mf = run_dir / "meta.json"
        if not mf.exists():
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        meta = json.loads(mf.read_text(encoding="utf-8"))
        if req.run_name is not None:
            meta["run_name"] = req.run_name.strip()[:80]
            if isinstance(meta.get("train_config"), dict):
                meta["train_config"]["run_name"] = meta["run_name"]
        if req.run_note is not None:
            meta["run_note"] = req.run_note.strip()
            if isinstance(meta.get("train_config"), dict):
                meta["train_config"]["run_note"] = meta["run_note"]
        if req.folder is not None:
            meta["folder"] = req.folder.strip()[:48]
            if isinstance(meta.get("train_config"), dict):
                meta["train_config"]["folder"] = meta["folder"]
        mf.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"meta": _enrich_run_meta_lite(meta, include_ir=True)}

    @app.delete("/api/verify/runs/{run_id}")
    def api_verify_delete_run(run_id: str) -> dict[str, Any]:
        run_dir = _safe_child_path(get_work_dir() / "runs", run_id, label="run_id")
        if not run_dir.exists() or not run_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        shutil.rmtree(run_dir)
        return {"deleted": run_id}

    @app.post("/api/verify/runs/{run_id}/rerun")
    def api_verify_rerun(run_id: str, req: VerifyRerunRequest) -> dict[str, Any]:
        if not TORCH_AVAILABLE:
            raise HTTPException(status_code=503, detail="PyTorch is required to re-run verification.")
        import torch
        from .data.dataset import ERA5Pack
        from .eval.verification import run_verification
        from .graph.compiler import compile_model
        from .train.trainer import pick_device

        work_dir = get_work_dir()
        run_dir = _safe_child_path(work_dir / "runs", run_id, label="run_id")
        mf = run_dir / "meta.json"
        if not mf.exists():
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        meta = json.loads(mf.read_text(encoding="utf-8"))
        pack_dir = _safe_child_path(work_dir / "datasets", str(meta["pack_id"]), label="pack_id")
        pack = ERA5Pack(pack_dir)
        ir = ModelIR.model_validate(meta["ir"])
        ds_cfg = DatasetConfig.model_validate(meta["dataset_config"])
        device = pick_device("auto")
        model = compile_model(ir, ds_cfg, stats=pack.stats)
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device, weights_only=True))
        ver = run_verification(
            model,
            pack,
            device,
            max_lead_hours=req.max_lead_hours,
            max_inits=max(4, min(120, req.max_inits)),
        )
        (run_dir / "verification.json").write_text(json.dumps(ver, ensure_ascii=False), encoding="utf-8")
        return {"run_id": run_id, "verification": ver}

    @app.post("/api/verify/runs/{run_id}/case")
    def api_verify_case(run_id: str, req: VerifyCaseRequest) -> dict[str, Any]:
        if not TORCH_AVAILABLE:
            raise HTTPException(status_code=503, detail="PyTorch is required for real case rollout.")
        from .eval.verification import run_case_rollout

        work_dir = get_work_dir()
        _safe_child_path(work_dir / "runs", run_id, label="run_id")
        try:
            return run_case_rollout(
                work_dir,
                run_id,
                init_idx=req.init_idx,
                variable=req.variable,
                max_lead_hours=req.max_lead_hours,
                perturbations=req.perturbations or None,
                init_time=req.init_time,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # Serve static built frontend if present
    dist_dir = Path(os.environ.get("WEATHER_TOY_STATIC_DIR", str(DEFAULT_FRONTEND_DIST))).resolve()
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            if full_path:
                candidate = (dist_dir / full_path).resolve()
                if not candidate.is_relative_to(dist_dir):
                    raise HTTPException(status_code=404, detail="Not found")
                if candidate.is_file():
                    return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
