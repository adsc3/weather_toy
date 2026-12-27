"""WeatherBench 2 style Forecast Verification engine on real held-out ERA5 Test data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..data.dataset import ERA5Pack
from ..data.wb2_fetcher import hours_to_iso
from ..graph.compiler import CompiledWeatherModel, compile_model
from ..graph.schema import LAT_SIZE, LON_SIZE, DatasetConfig, ModelIR


def _lat_weights_2d(lats_deg: np.ndarray) -> np.ndarray:
    """Area weights [32, 1] normalized so mean over latitude = 1."""
    w = np.cos(np.deg2rad(lats_deg)).astype(np.float64)
    w = np.clip(w, 1e-4, None)
    w = w / w.mean()
    return w[:, None]


def _weighted_rmse(pred: np.ndarray, truth: np.ndarray, w_mask: np.ndarray) -> float:
    """pred, truth: [..., Lat, Lon]; w_mask: [Lat, Lon] non-negative weights."""
    sq = (pred.astype(np.float64) - truth.astype(np.float64)) ** 2
    grid_cells = max(1, int(w_mask.shape[0]) * int(w_mask.shape[1]))
    denom = float(w_mask.sum()) * (sq.size // grid_cells)
    return float(np.sqrt(np.sum(sq * w_mask) / max(1e-12, denom)))


def _weighted_mae(pred: np.ndarray, truth: np.ndarray, w_mask: np.ndarray) -> float:
    ab = np.abs(pred.astype(np.float64) - truth.astype(np.float64))
    grid_cells = max(1, int(w_mask.shape[0]) * int(w_mask.shape[1]))
    denom = float(w_mask.sum()) * (ab.size // grid_cells)
    return float(np.sum(ab * w_mask) / max(1e-12, denom))


def _weighted_bias(pred: np.ndarray, truth: np.ndarray, w_mask: np.ndarray) -> float:
    df = pred.astype(np.float64) - truth.astype(np.float64)
    grid_cells = max(1, int(w_mask.shape[0]) * int(w_mask.shape[1]))
    denom = float(w_mask.sum()) * (df.size // grid_cells)
    return float(np.sum(df * w_mask) / max(1e-12, denom))


def _weighted_acc(
    pred: np.ndarray, truth: np.ndarray, clim: np.ndarray, w_mask: np.ndarray
) -> float:
    """WeatherBench 2 lat-weighted Anomaly Correlation Coefficient averaged over cases."""
    pa = pred.astype(np.float64) - clim.astype(np.float64)
    ta = truth.astype(np.float64) - clim.astype(np.float64)
    w_sum = max(1e-12, float(w_mask.sum()))

    # Compute per-case ACC then average (WMO / WB2 standard)
    if pa.ndim == 2:
        pa = pa[None, ...]
        ta = ta[None, ...]

    accs: list[float] = []
    for k in range(pa.shape[0]):
        p = pa[k]
        t = ta[k]
        p_mean = float(np.sum(w_mask * p) / w_sum)
        t_mean = float(np.sum(w_mask * t) / w_sum)
        dp = p - p_mean
        dt = t - t_mean
        num = float(np.sum(w_mask * dp * dt))
        den = float(np.sqrt(np.sum(w_mask * dp * dp) * np.sum(w_mask * dt * dt)))
        if den > 1e-12:
            accs.append(num / den)
    return float(np.mean(accs)) if accs else 0.0


def _activity_ratio(
    pred: np.ndarray, truth: np.ndarray, clim: np.ndarray, w_mask: np.ndarray
) -> float:
    """Ratio of forecast anomaly std to truth anomaly std (1.0 = sharp, <0.7 = heavily blurred)."""
    pa = pred.astype(np.float64) - clim.astype(np.float64)
    ta = truth.astype(np.float64) - clim.astype(np.float64)
    w_sum = max(1e-12, float(w_mask.sum()))
    p_std = float(np.sqrt(np.mean(np.sum(w_mask * pa * pa, axis=(-2, -1)) / w_sum)))
    t_std = float(np.sqrt(np.mean(np.sum(w_mask * ta * ta, axis=(-2, -1)) / w_sum)))
    return float(p_std / max(1e-12, t_std))


def _zonal_power_spectrum(arr: np.ndarray, lats_deg: np.ndarray) -> list[float]:
    """Mean zonal FFT power spectrum over mid-latitudes (28-62 deg N/S), wavenumbers k=1..min(60, lon/2-1)."""
    mid_mask = (np.abs(lats_deg) >= 28.0) & (np.abs(lats_deg) <= 62.0)
    sub = arr[..., mid_mask, :].astype(np.float64)
    spec = np.fft.rfft(sub, axis=-1, norm="ortho")
    power = (np.abs(spec) ** 2).mean(axis=tuple(range(spec.ndim - 1)))
    max_k = min(60, max(1, arr.shape[-1] // 2 - 1))
    return [round(float(x), 3) for x in power[1 : max_k + 1]]


def _region_masks(lats_deg: np.ndarray, lons_deg: np.ndarray) -> dict[str, tuple[str, np.ndarray]]:
    h, w = int(len(lats_deg)), int(len(lons_deg))
    w_lat = _lat_weights_2d(lats_deg)
    lat_2d = np.broadcast_to(lats_deg[:, None], (h, w))
    lon_2d = np.broadcast_to(lons_deg[None, :], (h, w))
    base_w = np.broadcast_to(w_lat, (h, w))

    masks = {
        "global": ("全球 (Global)", base_w.copy()),
        "nh_extratropics": ("北半球中高緯度 (20–90°N)", base_w * (lat_2d >= 20.0)),
        "tropics": ("熱帯 (20°S–20°N)", base_w * (np.abs(lat_2d) < 20.0)),
        "sh_extratropics": ("南半球中高緯度 (20–90°S)", base_w * (lat_2d <= -20.0)),
        "east_asia": (
            "東アジア・日本周辺 (20–55°N, 115–160°E)",
            base_w * ((lat_2d >= 20.0) & (lat_2d <= 55.0) & (lon_2d >= 115.0) & (lon_2d <= 160.0)),
        ),
    }
    return masks


def _interpolate_crossing(xs: list[int], ys: list[float], threshold: float, below: bool = True) -> float | None:
    """Return interpolated lead hour where y crosses threshold."""
    if not xs:
        return None
    for i in range(len(xs)):
        hit = (ys[i] < threshold) if below else (ys[i] > threshold)
        if hit:
            if i == 0:
                return float(xs[0])
            y0, y1 = ys[i - 1], ys[i]
            x0, x1 = xs[i - 1], xs[i]
            if abs(y1 - y0) < 1e-9:
                return float(x1)
            frac = (threshold - y0) / (y1 - y0)
            return round(float(x0 + frac * (x1 - x0)), 1)
    return float(xs[-1])


def _select_test_inits(
    pack: ERA5Pack, history_steps: int, n_steps: int, max_inits: int = 32
) -> list[int]:
    test_set = set(int(i) for i in pack.test_idx)
    # Use a fixed minimum history margin (>=4) so runs with different history_steps (1..4)
    # evaluate on the exact same test initial timestamps for strict A/B comparison.
    margin = max(history_steps, 4)
    valid = [
        int(t)
        for t in pack.test_idx
        if all((int(t) - k) in test_set for k in range(margin))
        and all((int(t) + s) in test_set for s in range(1, n_steps + 1))
    ]
    if not valid and margin > history_steps:
        valid = [
            int(t)
            for t in pack.test_idx
            if all((int(t) - k) in test_set for k in range(history_steps))
            and all((int(t) + s) in test_set for s in range(1, n_steps + 1))
        ]
    if not valid:
        # Fallback to tail of dataset if test split is very short
        n = len(pack.timestamps)
        start = max(margin, n - n_steps - max_inits * 4)
        valid = list(range(start, max(start + 1, n - n_steps)))
    if len(valid) <= max_inits:
        return valid
    # Evenly sample across the entire test period (all seasons)
    lin = np.linspace(0, len(valid) - 1, max_inits, dtype=int)
    return [valid[i] for i in lin]


@torch.no_grad()
def run_verification(
    model: CompiledWeatherModel,
    pack: ERA5Pack,
    device: torch.device,
    max_lead_hours: int = 120,
    max_inits: int = 32,
    include_regional_curves: bool = True,
) -> dict[str, Any]:
    """Execute full WeatherBench-grade verification on held-out ERA5 Test data."""
    model.eval()
    model.to(device)

    step_h = pack.step_hours
    n_steps = max(1, max_lead_hours // step_h)
    lead_hours = [(s + 1) * step_h for s in range(n_steps)]
    h_steps = model.history_steps

    inits = _select_test_inits(pack, h_steps, n_steps, max_inits=max_inits)
    n_cases = len(inits)
    n_vars = len(pack.variables)

    # Assemble batched initial histories & future forcings matching model's selected features
    hist_np = np.stack([pack.prog_norm[t - h_steps + 1 : t + 1] for t in inits], axis=0)  # [N, H, 32, 64, C]
    forc_np = np.stack(
        [pack.build_forcing_seq(t, n_steps, model.forcing_features) for t in inits], axis=0
    )
    static_t = torch.from_numpy(pack.select_static(model.static_features)).to(device)

    # Run inference in memory-safe chunks on GPU with bf16/fp16 autocast
    from contextlib import nullcontext

    pred_norm_chunks: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if pack.lat_size > 64:
        chunk_sz = 8 if device.type == "cuda" else 4
    else:
        chunk_sz = 16 if device.type == "cuda" else 16
    i0 = 0
    while i0 < n_cases:
        cur_sz = min(chunk_sz, n_cases - i0)
        try:
            hb = torch.from_numpy(hist_np[i0 : i0 + cur_sz]).to(device)
            fb = torch.from_numpy(forc_np[i0 : i0 + cur_sz]).to(device)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True)
                if use_amp
                else nullcontext()
            )
            with amp_ctx:
                pb = model.rollout(hb, static_t, fb)  # [B, K, Lat, Lon, C]
            pred_norm_chunks.append(pb.float().cpu().numpy())
            i0 += cur_sz
        except RuntimeError as exc:
            is_oom = (
                (hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError))
                or "out of memory" in str(exc).lower()
            )
            if not is_oom or chunk_sz <= 1:
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            chunk_sz = max(1, chunk_sz // 2)

    pred_norm = np.concatenate(pred_norm_chunks, axis=0)
    # Denormalize back to physical units
    pred_phys = pred_norm * pack.std[None, None, None, None, :] + pack.mean[None, None, None, None, :]

    truth_phys = np.stack([pack.prog[t + 1 : t + 1 + n_steps] for t in inits], axis=0)  # [N, K, Lat, Lon, C]
    pers_phys = np.stack(
        [np.repeat(pack.prog[t : t + 1], n_steps, axis=0) for t in inits], axis=0
    )  # [N, K, Lat, Lon, C]
    clim_phys = np.stack(
        [np.stack([pack.climatology_for_index(t + 1 + s) for s in range(n_steps)], axis=0) for t in inits],
        axis=0,
    )  # [N, K, Lat, Lon, C]

    regions = _region_masks(pack.latitudes, pack.longitudes)
    w_global = regions["global"][1]
    max_k = min(60, max(1, pack.lon_size // 2 - 1))
    wavenumbers = list(range(1, max_k + 1))

    # Headline lead indices for spatial maps & spectra (24h, 72h, 120h)
    headline_hours = [h for h in (24, 72, 120) if h in lead_hours]
    if not headline_hours:
        headline_hours = [lead_hours[-1]]

    per_variable: dict[str, Any] = {}
    for vi, vkey in enumerate(pack.variables):
        v_std = float(pack.std[vi])
        dec = 4 if v_std < 2.0 else (3 if v_std < 20.0 else 2)
        p_v = pred_phys[..., vi]  # [N, K, Lat, Lon]
        t_v = truth_phys[..., vi]
        pe_v = pers_phys[..., vi]
        cl_v = clim_phys[..., vi]

        model_rmse: list[float] = []
        pers_rmse: list[float] = []
        clim_rmse: list[float] = []
        model_acc: list[float] = []
        pers_acc: list[float] = []
        model_bias: list[float] = []
        model_mae: list[float] = []
        activity_ratio: list[float] = []

        for s in range(n_steps):
            model_rmse.append(round(_weighted_rmse(p_v[:, s], t_v[:, s], w_global), dec))
            pers_rmse.append(round(_weighted_rmse(pe_v[:, s], t_v[:, s], w_global), dec))
            clim_rmse.append(round(_weighted_rmse(cl_v[:, s], t_v[:, s], w_global), dec))
            model_acc.append(round(_weighted_acc(p_v[:, s], t_v[:, s], cl_v[:, s], w_global), 4))
            pers_acc.append(round(_weighted_acc(pe_v[:, s], t_v[:, s], cl_v[:, s], w_global), 4))
            model_bias.append(round(_weighted_bias(p_v[:, s], t_v[:, s], w_global), dec))
            model_mae.append(round(_weighted_mae(p_v[:, s], t_v[:, s], w_global), dec))
            activity_ratio.append(round(_activity_ratio(p_v[:, s], t_v[:, s], cl_v[:, s], w_global), 3))

        acc_06 = _interpolate_crossing(lead_hours, model_acc, 0.6, below=True)
        beats_pers = 0
        for h, mr, pr in zip(lead_hours, model_rmse, pers_rmse):
            if mr < pr:
                beats_pers = h

        by_region: dict[str, Any] = {}
        if include_regional_curves:
            for rkey, (rlabel, rmask) in regions.items():
                if rkey == "global":
                    continue
                r_model_rmse: list[float] = []
                r_pers_rmse: list[float] = []
                r_clim_rmse: list[float] = []
                r_model_acc: list[float] = []
                r_pers_acc: list[float] = []
                r_model_bias: list[float] = []
                r_model_mae: list[float] = []
                r_activity: list[float] = []

                for s in range(n_steps):
                    r_model_rmse.append(round(_weighted_rmse(p_v[:, s], t_v[:, s], rmask), dec))
                    r_pers_rmse.append(round(_weighted_rmse(pe_v[:, s], t_v[:, s], rmask), dec))
                    r_clim_rmse.append(round(_weighted_rmse(cl_v[:, s], t_v[:, s], rmask), dec))
                    r_model_acc.append(round(_weighted_acc(p_v[:, s], t_v[:, s], cl_v[:, s], rmask), 4))
                    r_pers_acc.append(round(_weighted_acc(pe_v[:, s], t_v[:, s], cl_v[:, s], rmask), 4))
                    r_model_bias.append(round(_weighted_bias(p_v[:, s], t_v[:, s], rmask), dec))
                    r_model_mae.append(round(_weighted_mae(p_v[:, s], t_v[:, s], rmask), dec))
                    r_activity.append(round(_activity_ratio(p_v[:, s], t_v[:, s], cl_v[:, s], rmask), 3))

                r_acc_06 = _interpolate_crossing(lead_hours, r_model_acc, 0.6, below=True)
                r_beats_pers = 0
                for h, mr, pr in zip(lead_hours, r_model_rmse, r_pers_rmse):
                    if mr < pr:
                        r_beats_pers = h

                by_region[rkey] = {
                    "region": rkey,
                    "label": rlabel,
                    "model_rmse": r_model_rmse,
                    "persistence_rmse": r_pers_rmse,
                    "climatology_rmse": r_clim_rmse,
                    "model_acc": r_model_acc,
                    "persistence_acc": r_pers_acc,
                    "model_bias": r_model_bias,
                    "model_mae": r_model_mae,
                    "activity_ratio": r_activity,
                    "acc_06_hours": r_acc_06,
                    "beats_persistence_until_hours": r_beats_pers,
                }

        # Spatial maps, spectra, and regional tables at 24h / 72h / 120h
        by_lead: dict[str, Any] = {}
        for lh in headline_hours:
            si = lead_hours.index(lh)
            diff_s = p_v[:, si] - t_v[:, si]  # [N, Lat, Lon]
            sp_rmse = np.sqrt(np.mean(diff_s**2, axis=0))
            sp_bias = np.mean(diff_s, axis=0)

            reg_rows = []
            for rkey, (rlabel, rmask) in regions.items():
                reg_rows.append(
                    {
                        "region": rkey,
                        "label": rlabel,
                        "rmse": round(_weighted_rmse(p_v[:, si], t_v[:, si], rmask), dec),
                        "persistence_rmse": round(_weighted_rmse(pe_v[:, si], t_v[:, si], rmask), dec),
                        "climatology_rmse": round(_weighted_rmse(cl_v[:, si], t_v[:, si], rmask), dec),
                        "acc": round(_weighted_acc(p_v[:, si], t_v[:, si], cl_v[:, si], rmask), 4),
                        "bias": round(_weighted_bias(p_v[:, si], t_v[:, si], rmask), dec),
                        "mae": round(_weighted_mae(p_v[:, si], t_v[:, si], rmask), dec),
                    }
                )

            by_lead[str(lh)] = {
                "lead_hour": lh,
                "spatial_rmse": np.round(sp_rmse.reshape(-1), dec).tolist(),
                "spatial_rmse_max": round(float(sp_rmse.max()), dec),
                "spatial_bias": np.round(sp_bias.reshape(-1), dec).tolist(),
                "spatial_bias_absmax": round(float(np.abs(sp_bias).max()), dec),
                "truth_spectrum": _zonal_power_spectrum(t_v[:, si], pack.latitudes),
                "pred_spectrum": _zonal_power_spectrum(p_v[:, si], pack.latitudes),
                "regions": reg_rows,
            }

        var_entry: dict[str, Any] = {
            "variable": vkey,
            "unit": pack.units[vi],
            "model_rmse": model_rmse,
            "persistence_rmse": pers_rmse,
            "climatology_rmse": clim_rmse,
            "model_acc": model_acc,
            "persistence_acc": pers_acc,
            "model_bias": model_bias,
            "model_mae": model_mae,
            "activity_ratio": activity_ratio,
            "acc_06_hours": acc_06,
            "beats_persistence_until_hours": beats_pers,
            "by_lead": by_lead,
        }
        if include_regional_curves:
            var_entry["by_region"] = by_region
        per_variable[vkey] = var_entry

    # Case study ranking by primary variable (v0) at 72h (or max available lead)
    ref_lh = 72 if 72 in lead_hours else lead_hours[-1]
    ref_si = lead_hours.index(ref_lh)
    p0_std = float(pack.std[0])
    dec0 = 4 if p0_std < 2.0 else (3 if p0_std < 20.0 else 2)
    p0 = pred_phys[:, ref_si, :, :, 0]
    t0 = truth_phys[:, ref_si, :, :, 0]
    c0 = clim_phys[:, ref_si, :, :, 0]
    case_summaries = []
    for ci, init_idx in enumerate(inits):
        r = round(_weighted_rmse(p0[ci], t0[ci], w_global), dec0)
        a = round(_weighted_acc(p0[ci], t0[ci], c0[ci], w_global), 4)
        case_summaries.append(
            {
                "init_idx": int(init_idx),
                "init_time": hours_to_iso(int(pack.timestamps[init_idx])),
                "rmse_ref": r,
                "acc_ref": a,
                "tag": "",
            }
        )
    if case_summaries:
        sorted_by_err = sorted(range(len(case_summaries)), key=lambda i: case_summaries[i]["rmse_ref"])
        case_summaries[sorted_by_err[0]]["tag"] = "best"
        case_summaries[sorted_by_err[len(sorted_by_err) // 2]]["tag"] = "median"
        case_summaries[sorted_by_err[-1]]["tag"] = "worst"

    return {
        "mode": "real-era5",
        "pack_id": pack.manifest.get("pack_id", pack.ds_dir.name),
        "resolution": pack.resolution,
        "grid_shape": [pack.lat_size, pack.lon_size],
        "n_inits": n_cases,
        "step_hours": step_h,
        "lead_hours": lead_hours,
        "headline_hours": headline_hours,
        "wavenumbers": wavenumbers,
        "variables": pack.variables,
        "primary_variable": pack.variables[0],
        "per_variable": per_variable,
        "cases": case_summaries,
    }


@torch.no_grad()
def run_case_rollout(
    work_dir: Path,
    run_id: str,
    init_idx: int,
    variable: str,
    max_lead_hours: int = 120,
    perturbations: list[dict[str, float]] | None = None,
    init_time: str | None = None,
) -> dict[str, Any]:
    """Run real PyTorch autoregressive forecast (and optional butterfly perturbation) for 1 test date."""
    run_dir = work_dir / "runs" / run_id
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    pack = ERA5Pack(work_dir / "datasets" / meta["pack_id"])
    ir = ModelIR.model_validate(meta["ir"])
    ds_cfg = DatasetConfig.model_validate(meta["dataset_config"]).model_copy(
        update={"resolution": pack.resolution}
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = compile_model(ir, ds_cfg, stats=pack.stats)
    state = torch.load(run_dir / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    step_h = pack.step_hours
    n_steps = max(1, max_lead_hours // step_h)
    h_steps = model.history_steps
    max_valid_idx = len(pack.timestamps) - n_steps - 1

    if init_time:
        matched_idx = next(
            (i for i, ts in enumerate(pack.timestamps) if hours_to_iso(int(ts)) == init_time),
            None,
        )
        if matched_idx is None or matched_idx < h_steps - 1 or matched_idx > max_valid_idx:
            raise ValueError(
                f"初期時刻 {init_time} はこの実験のデータパック（{meta['pack_id']}）に含まれないかロールアウト範囲外です。"
            )
        init_idx = matched_idx
    else:
        # Clamp init_idx safely
        init_idx = max(h_steps - 1, min(max_valid_idx, int(init_idx)))
    if variable not in pack.variables:
        variable = pack.variables[0]
    vi = pack.variables.index(variable)

    hist_np = pack.prog_norm[init_idx - h_steps + 1 : init_idx + 1].copy()  # [H, Lat, Lon, C]
    forc_np = pack.build_forcing_seq(init_idx, n_steps, model.forcing_features)
    static_t = torch.from_numpy(pack.select_static(model.static_features)).to(device)

    # Control rollout
    ctrl_norm = model.rollout(
        torch.from_numpy(hist_np[None]).to(device),
        static_t,
        torch.from_numpy(forc_np[None]).to(device),
    )[0].cpu().numpy()  # [K, Lat, Lon, C]
    ctrl_phys = ctrl_norm * pack.std + pack.mean
    truth_phys = pack.prog[init_idx + 1 : init_idx + 1 + n_steps]

    # Include lead=0h snapshot too
    lead_hours = [0] + [(s + 1) * step_h for s in range(n_steps)]
    truth_seq = np.concatenate([pack.prog[init_idx : init_idx + 1, :, :, vi], truth_phys[:, :, :, vi]], axis=0)
    ctrl_seq = np.concatenate([pack.prog[init_idx : init_idx + 1, :, :, vi], ctrl_phys[:, :, :, vi]], axis=0)

    pert_seq = None
    if perturbations:
        hist_pert = hist_np.copy()
        lat_grid = pack.latitudes[:, None]
        lon_grid = pack.longitudes[None, :]
        delta_phys = np.zeros((pack.lat_size, pack.lon_size), dtype=np.float32)
        for p in perturbations:
            p_lat = float(p.get("latDeg", 36.0))
            p_lon = float(p.get("lonDeg", 140.0))
            amp = float(p.get("ampMeters", 160.0))
            # Scale amplitude to the selected variable's natural scale
            var_scale = 1.0 if variable == "Z500" else (0.6 * float(pack.std[vi])) / 160.0
            d_lon = ((lon_grid - p_lon + 540.0) % 360.0) - 180.0
            d_lat = lat_grid - p_lat
            delta_phys += (amp * var_scale) * np.exp(-(d_lon**2) / (2 * 11.5**2) - (d_lat**2) / (2 * 9.5**2))

        delta_norm = delta_phys / float(pack.std[vi])
        # Apply perturbation to the latest initial step (t=0)
        hist_pert[-1, :, :, vi] += delta_norm
        p_norm = model.rollout(
            torch.from_numpy(hist_pert[None]).to(device),
            static_t,
            torch.from_numpy(forc_np[None]).to(device),
        )[0].cpu().numpy()
        p_phys = p_norm * pack.std + pack.mean
        init_pert_phys = pack.prog[init_idx, :, :, vi] + delta_phys
        pert_seq = np.concatenate([init_pert_phys[None, ...], p_phys[:, :, :, vi]], axis=0)

    dec = 4 if float(pack.std[vi]) < 2.0 else 2
    return {
        "run_id": run_id,
        "resolution": pack.resolution,
        "lat_size": pack.lat_size,
        "lon_size": pack.lon_size,
        "init_idx": init_idx,
        "init_time": hours_to_iso(int(pack.timestamps[init_idx])),
        "variable": variable,
        "unit": pack.units[vi],
        "lead_hours": lead_hours,
        "truth": [np.round(truth_seq[k].reshape(-1), dec).tolist() for k in range(len(lead_hours))],
        "control": [np.round(ctrl_seq[k].reshape(-1), dec).tolist() for k in range(len(lead_hours))],
        "perturbed": (
            [np.round(pert_seq[k].reshape(-1), dec).tolist() for k in range(len(lead_hours))]
            if pert_seq is not None
            else None
        ),
    }
