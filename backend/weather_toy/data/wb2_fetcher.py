"""Fetch real 64x32 ERA5 & hourly climatology from WeatherBench 2 public GCS Zarr."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..graph.schema import LAT_SIZE, LON_SIZE, WB2_ZARR_URI, DatasetConfig, get_resolution_spec

WB2_CLIM_URI = (
    "gs://weatherbench2/datasets/era5-hourly-climatology/"
    "1990-2019_6h_64x32_equiangular_conservative.zarr"
)

G_GRAVITY = 9.80665

WB2_PRESSURE_LEVELS: list[int] = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

# Upper-air shorthand prefix -> (wb2_zarr_name, scale_factor, unit, jp_label, desc)
UPPER_VAR_FAMILIES: dict[str, tuple[str, float, str, str, str]] = {
    "Z": ("geopotential", 1.0 / G_GRAVITY, "m", "ジオポテンシャル高度", "気圧面高度（トラフ・リッジ・大規模循環）"),
    "T": ("temperature", 1.0, "K", "気温", "温度場・傾圧性・前線構造"),
    "U": ("u_component_of_wind", 1.0, "m/s", "東西風 (U)", "ジェット気流・偏西風・貿易風"),
    "V": ("v_component_of_wind", 1.0, "m/s", "南北風 (V)", "トラフ/リッジの蛇行・南北熱輸送"),
    "Q": ("specific_humidity", 1000.0, "g/kg", "比湿", "水蒸気量・大気の川・湿潤過程"),
    "W": ("vertical_velocity", 1.0, "Pa/s", "鉛直p速度 (ω)", "上昇流（負）・下降流（正）"),
    "WS": ("wind_speed", 1.0, "m/s", "風速", "水平風速の大きさ √(U²+V²)"),
}

# Surface / single-level shorthand -> (wb2_zarr_name, scale_factor, unit, jp_label, desc)
SURFACE_VAR_FAMILIES: dict[str, tuple[str, float, str, str, str]] = {
    "MSLP": ("mean_sea_level_pressure", 0.01, "hPa", "海面更正気圧", "地上の高気圧・低気圧中心"),
    "T2M": ("2m_temperature", 1.0, "K", "地上2m気温", "地表面付近の気温（日射・季節変化が強い）"),
    "U10": ("10m_u_component_of_wind", 1.0, "m/s", "地上10m東西風", "地表面付近の東西風成分"),
    "V10": ("10m_v_component_of_wind", 1.0, "m/s", "地上10m南北風", "地表面付近の南北風成分"),
    "WS10": ("10m_wind_speed", 1.0, "m/s", "地上10m風速", "地上10m水平風速"),
    "TP6H": ("total_precipitation_6hr", 1000.0, "mm/6h", "6時間積算降水量", "間欠的な降水場（Loss設計の実験に最適）"),
    "SP": ("surface_pressure", 0.01, "hPa", "地表面気圧", "地形の影響を直接受ける地上気圧"),
    "TCWV": ("total_column_water_vapour", 1.0, "kg/m²", "可降水量 (TCWV)", "大気柱全体の水蒸気総量"),
    "TCC": ("total_cloud_cover", 1.0, "0-1", "全雲量", "格子内の雲被覆率 (0〜1)"),
    "SST": ("sea_surface_temperature", 1.0, "K", "海面水温 (SST)", "海面温度（陸地は海洋平均で補完）"),
    "TISR": ("toa_incident_solar_radiation_6hr", 1e-6, "MJ/m²", "上端6h日射量", "大気上端への6時間積算入射太陽放射"),
}

# Legacy default 5-variable mapping preserved for backward compatibility
VAR_SPEC: dict[str, tuple[str, int | None, float, str]] = {
    "Z500": ("geopotential", 500, 1.0 / G_GRAVITY, "m"),
    "T850": ("temperature", 850, 1.0, "K"),
    "U500": ("u_component_of_wind", 500, 1.0, "m/s"),
    "V500": ("v_component_of_wind", 500, 1.0, "m/s"),
    "MSLP": ("mean_sea_level_pressure", None, 0.01, "hPa"),
}

_UPPER_KEY_RE = re.compile(r"^(WS|Z|T|U|V|Q|W)(\d{2,4})$", re.IGNORECASE)
_RAW_KEY_RE = re.compile(r"^([a-z0-9_]+)(?:@(\d{2,4}))?$", re.IGNORECASE)


@dataclass(frozen=True)
class ResolvedVarSpec:
    key: str
    wb2_name: str
    level: int | None
    scale: float
    unit: str
    label: str
    derived: str | None = None  # optional fallback derivation (e.g. "wind_speed" / "10m_wind_speed")


def resolve_var_spec(vkey: str) -> ResolvedVarSpec:
    """Resolve standard shorthand (Z500, Q700, T2M, TP6H) or raw WB2 Zarr spec (name or name@level)."""
    raw = vkey.strip()
    upper = raw.upper()

    if upper in SURFACE_VAR_FAMILIES:
        wb_name, scale, unit, label, _desc = SURFACE_VAR_FAMILIES[upper]
        derived = "10m_wind_speed" if upper == "WS10" else None
        return ResolvedVarSpec(
            key=upper,
            wb2_name=wb_name,
            level=None,
            scale=scale,
            unit=unit,
            label=label,
            derived=derived,
        )

    m_up = _UPPER_KEY_RE.match(raw)
    if m_up:
        prefix = m_up.group(1).upper()
        lvl = int(m_up.group(2))
        if lvl not in WB2_PRESSURE_LEVELS:
            raise ValueError(
                f"気圧面 {lvl} hPa は WeatherBench 2 ERA5 に含まれていません（対応: {', '.join(map(str, WB2_PRESSURE_LEVELS))} hPa）。"
            )
        wb_name, scale, unit, label, _desc = UPPER_VAR_FAMILIES[prefix]
        derived = "wind_speed" if prefix == "WS" else None
        return ResolvedVarSpec(
            key=f"{prefix}{lvl}",
            wb2_name=wb_name,
            level=lvl,
            scale=scale,
            unit=unit,
            label=f"{lvl}hPa {label}",
            derived=derived,
        )

    m_raw = _RAW_KEY_RE.match(raw)
    if m_raw:
        wb_name = m_raw.group(1)
        lvl = int(m_raw.group(2)) if m_raw.group(2) else None
        scale = 1.0 / G_GRAVITY if wb_name == "geopotential" else (0.01 if "pressure" in wb_name else 1.0)
        unit = "m" if wb_name == "geopotential" else ("hPa" if "pressure" in wb_name else "raw")
        lbl = f"{wb_name}@{lvl}hPa" if lvl is not None else wb_name
        return ResolvedVarSpec(
            key=raw,
            wb2_name=wb_name,
            level=lvl,
            scale=scale,
            unit=unit,
            label=lbl,
        )

    raise ValueError(f"未対応の変数キーです: {vkey}")


def get_variable_catalog(probe_zarr: bool = False) -> dict[str, Any]:
    """Return structured WB2 ERA5 variable catalog for UI builders, optionally probing live GCS Zarr."""
    catalog: dict[str, Any] = {
        "levels": list(WB2_PRESSURE_LEVELS),
        "upper_families": [
            {"prefix": k, "wb2_name": v[0], "unit": v[2], "name": v[3], "desc": v[4]}
            for k, v in UPPER_VAR_FAMILIES.items()
        ],
        "surface_vars": [
            {"key": k, "wb2_name": v[0], "unit": v[2], "name": v[3], "desc": v[4]}
            for k, v in SURFACE_VAR_FAMILIES.items()
        ],
    }
    if probe_zarr:
        try:
            ds = _open_gcs_zarr(WB2_ZARR_URI)
            zarr_upper: list[dict[str, Any]] = []
            zarr_surface: list[dict[str, Any]] = []
            for k in sorted(ds.array_keys()):
                arr = ds[k]
                dims = list(arr.attrs.get("_ARRAY_DIMENSIONS", []))
                if "time" in dims and "latitude" in dims and "longitude" in dims:
                    item = {
                        "wb2_name": k,
                        "unit": str(arr.attrs.get("units", "")),
                        "long_name": str(arr.attrs.get("long_name", k)),
                        "has_level": "level" in dims,
                    }
                    if "level" in dims:
                        zarr_upper.append(item)
                    else:
                        zarr_surface.append(item)
            catalog["zarr_upper"] = zarr_upper
            catalog["zarr_surface"] = zarr_surface
            catalog["probed"] = True
        except Exception as exc:
            catalog["probed"] = False
            catalog["probe_error"] = f"{type(exc).__name__}: {exc}"
    return catalog


EPOCH_1959 = dt.datetime(1959, 1, 1, 0, 0, tzinfo=dt.timezone.utc)


def hours_to_iso(hours_since_1959: int) -> str:
    t = EPOCH_1959 + dt.timedelta(hours=int(hours_since_1959))
    return t.strftime("%Y-%m-%dT%H:%MZ")


def hours_to_doy_hour(hours_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert int64 hours since 1959-01-01 to 1-indexed dayofyear [1..366] and hour [0,6,12,18]."""
    doy = np.empty(len(hours_arr), dtype=np.int32)
    hr = np.empty(len(hours_arr), dtype=np.int32)
    for idx, h in enumerate(hours_arr):
        t = EPOCH_1959 + dt.timedelta(hours=int(h))
        doy[idx] = t.timetuple().tm_yday
        hr[idx] = t.hour
    return doy, hr


def _orient_spatial_to_north_latlon(
    arr: np.ndarray,
    lats: np.ndarray,
    dims: list[str] | None = None,
) -> np.ndarray:
    """Ensure trailing axes are (lat, lon) ordered North (+lat) -> South (-lat)."""
    out = arr
    if dims and len(dims) >= 2:
        if dims[-2] == "longitude" and dims[-1] == "latitude":
            out = np.swapaxes(out, -2, -1)
    elif out.shape[-1] == len(lats) and out.shape[-2] != len(lats):
        out = np.swapaxes(out, -2, -1)
    if lats[0] < lats[-1]:
        out = np.flip(out, axis=-2)
    return np.ascontiguousarray(out, dtype=np.float32)


def _orient_lonlat_to_north_latlon(arr: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """Transpose trailing (..., lon, lat) -> (..., lat, lon) ordered North -> South."""
    return _orient_spatial_to_north_latlon(arr, lats, ["longitude", "latitude"])


def _sanitize_finite(arr: np.ndarray) -> np.ndarray:
    """Replace NaN/Inf (e.g. SST over land) with finite mean so PyTorch never receives NaNs."""
    if np.all(np.isfinite(arr)):
        return arr
    finite_mask = np.isfinite(arr)
    fill = float(arr[finite_mask].mean()) if np.any(finite_mask) else 0.0
    return np.where(finite_mask, arr, fill).astype(np.float32)


def _empirical_climatology(
    field_3d: np.ndarray,
    doy: np.ndarray,
    hour: np.ndarray,
) -> np.ndarray:
    """Build fallback [4, 366, Lat, Lon] climatology from fetched array when WB2 clim lacks a variable."""
    lat_sz, lon_sz = int(field_3d.shape[1]), int(field_3d.shape[2])
    clim = np.zeros((4, 366, lat_sz, lon_sz), dtype=np.float32)
    counts = np.zeros((4, 366), dtype=np.int32)
    h_bins = np.clip(hour // 6, 0, 3)
    d_bins = np.clip(doy - 1, 0, 365)
    for t_i in range(len(doy)):
        hb = int(h_bins[t_i])
        db = int(d_bins[t_i])
        clim[hb, db] += field_3d[t_i]
        counts[hb, db] += 1
    global_mean = field_3d.mean(axis=0).astype(np.float32)
    for hb in range(4):
        hour_mask = h_bins == hb
        hour_mean = field_3d[hour_mask].mean(axis=0).astype(np.float32) if np.any(hour_mask) else global_mean
        for db in range(366):
            if counts[hb, db] > 0:
                clim[hb, db] /= float(counts[hb, db])
            else:
                clim[hb, db] = hour_mean
    return clim


def pack_id_for_config(cfg: DatasetConfig) -> str:
    cleaned = [re.sub(r"[^a-z0-9_]+", "_", v.lower()).strip("_") for v in cfg.variables]
    vars_slug = "_".join(cleaned)
    if len(cleaned) > 5 or len(vars_slug) > 36:
        digest = hashlib.sha1(",".join(cfg.variables).encode("utf-8")).hexdigest()[:5]
        head = "_".join(cleaned[:3])
        vars_slug = f"{head}_plus{len(cleaned) - 3}v_{digest}"
    res = str(get_resolution_spec(cfg.resolution)["key"])
    prefix = "wb2" if res == "64x32" else f"wb2_{res}"
    return f"{prefix}_{vars_slug}_{cfg.start_year}_{cfg.end_year}_{cfg.step_hours}h"


def _open_gcs_zarr(uri: str):
    import fsspec
    import zarr

    zarr_major = int(str(getattr(zarr, "__version__", "2")).split(".")[0])
    if zarr_major >= 3:
        from zarr.storage import FsspecStore

        store = FsspecStore.from_url(
            uri,
            read_only=True,
            storage_options={"token": "anon"},
        )
        try:
            return zarr.open_group(store=store, mode="r", use_consolidated=True)
        except Exception:
            return zarr.open_group(store=store, mode="r", use_consolidated=False)

    mapper = fsspec.get_mapper(uri, token="anon")
    try:
        return zarr.open_consolidated(mapper, mode="r")
    except Exception:
        return zarr.open_group(mapper, mode="r")


def _slice_zarr_variable(
    z_group: Any,
    wb_name: str,
    t_slice: slice | None,
    lvl_i: int | None,
    scale: float,
    lats_raw: np.ndarray,
    is_clim: bool = False,
) -> np.ndarray:
    """Slice a variable from WB2 ERA5 or Climatology Zarr handling dimension order safely."""
    arr = z_group[wb_name]
    dims = list(arr.attrs.get("_ARRAY_DIMENSIONS", []))
    if is_clim:
        if lvl_i is not None:
            raw = np.asarray(arr[:, :, lvl_i, :, :], dtype=np.float32) * scale
        else:
            raw = np.asarray(arr[:, :, :, :], dtype=np.float32) * scale
        # Ensure leading (hour=4, dayofyear=366)
        if dims and len(dims) >= 2 and dims[0] == "dayofyear" and dims[1] == "hour":
            raw = np.swapaxes(raw, 0, 1)
    else:
        assert t_slice is not None
        if lvl_i is not None:
            raw = np.asarray(arr[t_slice, lvl_i, :, :], dtype=np.float32) * scale
        else:
            raw = np.asarray(arr[t_slice, :, :], dtype=np.float32) * scale
    out = _orient_spatial_to_north_latlon(raw, lats_raw, dims)
    return _sanitize_finite(out)


def _build_static_tensor(
    orog: np.ndarray,
    lsm: np.ndarray,
    lats_ns: np.ndarray,
    lons_deg: np.ndarray,
) -> np.ndarray:
    h, w = int(len(lats_ns)), int(len(lons_deg))
    orog_norm = (orog - orog.mean()) / (orog.std() + 1e-6)
    lat_rad = np.deg2rad(lats_ns)[:, None]
    lon_rad = np.deg2rad(lons_deg)[None, :]
    sin_lat = np.broadcast_to(np.sin(lat_rad), (h, w)).astype(np.float32)
    cos_lat = np.broadcast_to(np.cos(lat_rad), (h, w)).astype(np.float32)
    sin_lon = np.broadcast_to(np.sin(lon_rad), (h, w)).astype(np.float32)
    cos_lon = np.broadcast_to(np.cos(lon_rad), (h, w)).astype(np.float32)
    return np.stack([orog_norm, lsm, sin_lat, cos_lat, sin_lon, cos_lon], axis=-1).astype(np.float32)


def fetch_wb2_pack(
    cfg: DatasetConfig,
    work_dir: Path,
    pack_name: str | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Download only missing (resolution, variable, year) 6h ERA5 slices into era5_cache & emit a lightweight pack."""
    from .era5_cache import (
        assemble_from_cache,
        atomic_write_json,
        cache_id_for_spec,
        clim_meta_path,
        clim_status,
        group_contiguous_years,
        has_var_year,
        inspect_cache_plan,
        load_clim_wb2,
        load_static_cache,
        regrid_equiangular,
        save_clim_empirical_marker,
        save_clim_wb2,
        save_static_cache,
        save_var_year,
        static_is_cached,
        target_lat_lon_for_resolution,
        ts_year_path,
        var_meta_path,
        var_year_path,
    )

    def report(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    res_spec = get_resolution_spec(cfg.resolution)
    res = str(res_spec["key"])
    lat_size = int(res_spec["lat_size"])
    lon_size = int(res_spec["lon_size"])
    derived_from: str | None = res_spec.get("derived_from")
    zarr_uri = str(res_spec["zarr_uri"])
    clim_uri = str(res_spec["clim_uri"])
    dst_lats, dst_lons = target_lat_lon_for_resolution(res)

    # Validate all requested variable keys before touching cache or GCS
    resolved_specs = [resolve_var_spec(v) for v in cfg.variables]
    plan = inspect_cache_plan(cfg, work_dir)
    years_requested: list[int] = plan["years"]
    n_vars = len(resolved_specs)

    reused_vy = int(plan["hit_var_years"])
    downloaded_vy = 0
    downloaded_bytes = 0
    units_out: list[str] = []
    cache_refs: list[dict[str, Any]] = []

    # Step A: If this is a derived resolution (e.g. 128x64 from 240x121), locally regrid any cached parent shards first!
    if derived_from is not None:
        parent_lats: np.ndarray | None = None
        parent_lons: np.ndarray | None = None
        if static_is_cached(work_dir, derived_from):
            p_static, parent_lats, parent_lons = load_static_cache(work_dir, derived_from)
            if not static_is_cached(work_dir, res):
                report(10, f"ローカル {derived_from} 静的場から {res} へ再格子化中（DL不要）...")
                orog_r = regrid_equiangular(p_static[:, :, 0], parent_lats, parent_lons, dst_lats, dst_lons)
                lsm_r = regrid_equiangular(p_static[:, :, 1], parent_lats, parent_lons, dst_lats, dst_lons)
                static_r = _build_static_tensor(orog_r, lsm_r, dst_lats, dst_lons)
                save_static_cache(work_dir, static_r, dst_lats, dst_lons, resolution=res)
        if parent_lats is None or parent_lons is None:
            parent_lats, parent_lons = target_lat_lon_for_resolution(derived_from)

        for vi, spec in enumerate(resolved_specs):
            cid = cache_id_for_spec(spec)
            unit_str = spec.unit
            p_mp = var_meta_path(work_dir, cid, derived_from)
            if p_mp.exists():
                try:
                    pm = json.loads(p_mp.read_text(encoding="utf-8"))
                    if pm.get("unit"):
                        unit_str = str(pm["unit"])
                except Exception:
                    pass
            for y in years_requested:
                if (not has_var_year(work_dir, cid, y, res)) and has_var_year(work_dir, cid, y, derived_from):
                    report(18 + int((vi / max(1, n_vars)) * 20), f"ローカル再格子化 ({derived_from}→{res}): {cfg.variables[vi]} ({y})...")
                    arr_p = np.load(var_year_path(work_dir, cid, y, derived_from)).astype(np.float32)
                    ts_p = np.load(ts_year_path(work_dir, y, derived_from)).astype(np.int64)
                    arr_r = regrid_equiangular(arr_p, parent_lats, parent_lons, dst_lats, dst_lons)
                    save_var_year(work_dir, cid, y, arr_r, ts_p, spec, unit_str, resolution=res)
            if clim_status(work_dir, cid, res) == "missing":
                p_cs = clim_status(work_dir, cid, derived_from)
                if p_cs == "wb2_clim":
                    clim_p = load_clim_wb2(work_dir, cid, derived_from)
                    clim_r = regrid_equiangular(clim_p, parent_lats, parent_lons, dst_lats, dst_lons)
                    save_clim_wb2(work_dir, cid, clim_r, spec, unit_str, resolution=res)
                elif p_cs == "empirical":
                    save_clim_empirical_marker(work_dir, cid, spec, unit_str, resolution=res)

    # Recompute remaining missing directly at target resolution
    need_static_gcs = not static_is_cached(work_dir, res)
    missing_vars_by_idx: list[list[int]] = []
    need_clim_gcs = False
    for spec in resolved_specs:
        cid = cache_id_for_spec(spec)
        my = [y for y in years_requested if not has_var_year(work_dir, cid, y, res)]
        missing_vars_by_idx.append(my)
        if clim_status(work_dir, cid, res) == "missing":
            need_clim_gcs = True
    need_era5_gcs = need_static_gcs or any(len(my) > 0 for my in missing_vars_by_idx)

    if not need_era5_gcs and not need_clim_gcs:
        report(35, f"全要素・期間がローカル準備完了 ({res}・再利用 {reused_vy} 件)。パックを組み立て中...")
        for spec in resolved_specs:
            cid = cache_id_for_spec(spec)
            unit_str = spec.unit
            mp = var_meta_path(work_dir, cid, res)
            if mp.exists():
                try:
                    m_meta = json.loads(mp.read_text(encoding="utf-8"))
                    if m_meta.get("unit"):
                        unit_str = str(m_meta["unit"])
                except Exception:
                    pass
            c_state = clim_status(work_dir, cid, res)
            units_out.append(unit_str)
            cache_refs.append(
                {
                    "variable": spec.key,
                    "cache_id": cid,
                    "unit": unit_str,
                    "clim_source": "wb2_clim" if c_state == "wb2_clim" else "empirical",
                }
            )
    else:
        ds = None
        clim = None
        lats_raw = None
        lons_raw = None
        levels_raw = None
        all_ts_hours = None
        all_years = None
        lats_ns = None
        ds_keys: set[str] = set()
        clim_keys: set[str] = set()

        def _maybe_regrid(arr: np.ndarray, src_lats_ns: np.ndarray, src_lons_arr: np.ndarray) -> np.ndarray:
            if derived_from is None:
                return arr
            return regrid_equiangular(arr, src_lats_ns, src_lons_arr, dst_lats, dst_lons)

        if need_era5_gcs:
            report(
                4,
                f"WeatherBench 2 GCS Zarr ({res}) へ接続中（差分 {plan['unique_missing_var_years']} 件・約 {plan['missing_mb']} MB）...",
            )
            ds = _open_gcs_zarr(zarr_uri)
            lats_raw = np.asarray(ds["latitude"][:], dtype=np.float64)
            lons_raw = np.asarray(ds["longitude"][:], dtype=np.float64)
            levels_raw = np.asarray(ds["level"][:], dtype=np.int64)
            all_ts_hours = np.asarray(ds["time"][:], dtype=np.int64)
            lats_ns = lats_raw[::-1].copy() if lats_raw[0] < lats_raw[-1] else lats_raw.copy()
            base_dt64 = np.datetime64("1959-01-01T00:00:00", "h")
            all_dt = base_dt64 + all_ts_hours.astype("timedelta64[h]")
            all_years = all_dt.astype("datetime64[Y]").astype(int) + 1970
            ds_keys = set(ds.array_keys())

        if need_clim_gcs:
            report(8, f"1990–2019 気候値 Zarr ({res}) へ接続中...")
            clim = _open_gcs_zarr(clim_uri)
            clim_keys = set(clim.array_keys())
            if lats_raw is None:
                lats_raw = np.asarray(clim["latitude"][:], dtype=np.float64)
                lons_raw = np.asarray(clim["longitude"][:], dtype=np.float64)
                lats_ns = lats_raw[::-1].copy() if lats_raw[0] < lats_raw[-1] else lats_raw.copy()

        if need_static_gcs:
            assert ds is not None and lats_raw is not None and lons_raw is not None and lats_ns is not None
            report(10, f"静的場 (地形高度・海陸マスク, {res}) を取得中...")
            orog = _orient_spatial_to_north_latlon(
                np.asarray(ds["geopotential_at_surface"][:], dtype=np.float32),
                lats_raw,
                list(ds["geopotential_at_surface"].attrs.get("_ARRAY_DIMENSIONS", [])),
            )
            lsm = _orient_spatial_to_north_latlon(
                np.asarray(ds["land_sea_mask"][:], dtype=np.float32),
                lats_raw,
                list(ds["land_sea_mask"].attrs.get("_ARRAY_DIMENSIONS", [])),
            )
            if derived_from is not None:
                orog = _maybe_regrid(orog, lats_ns, lons_raw)
                lsm = _maybe_regrid(lsm, lats_ns, lons_raw)
                out_lats, out_lons = dst_lats, dst_lons
            else:
                out_lats, out_lons = lats_ns.astype(np.float32), lons_raw.astype(np.float32)
            static = _build_static_tensor(orog, lsm, out_lats, out_lons)
            save_static_cache(work_dir, static, out_lats, out_lons, resolution=res)
            downloaded_bytes += int(static.nbytes)

        for vi, spec in enumerate(resolved_specs):
            vkey = cfg.variables[vi]
            wb_name = spec.wb2_name
            level = spec.level
            scale = spec.scale
            cid = cache_id_for_spec(spec)
            missing_years = missing_vars_by_idx[vi]

            base_pct = 14 + int((vi / max(1, n_vars)) * 68)
            unit_str = spec.unit
            mp = var_meta_path(work_dir, cid, res)
            if mp.exists():
                try:
                    m_meta = json.loads(mp.read_text(encoding="utf-8"))
                    if m_meta.get("unit"):
                        unit_str = str(m_meta["unit"])
                except Exception:
                    pass

            lvl_i: int | None = None
            if missing_years:
                assert ds is not None and levels_raw is not None and all_years is not None and all_ts_hours is not None and lats_raw is not None and lons_raw is not None and lats_ns is not None
                if level is not None:
                    lvl_matches = np.where(levels_raw == level)[0]
                    if len(lvl_matches) == 0:
                        raise ValueError(f"高度 {level} hPa がデータセットに見つかりません。")
                    lvl_i = int(lvl_matches[0])

                for y0, y1 in group_contiguous_years(missing_years):
                    in_range = np.where((all_years >= y0) & (all_years <= y1))[0]
                    if len(in_range) == 0:
                        raise ValueError(f"指定年 {y0}–{y1} のデータが WeatherBench 2 ERA5 に見つかりません。")
                    t_slice = slice(int(in_range[0]), int(in_range[-1]) + 1, 1)
                    report(base_pct, f"差分取得中 ({res}): {vkey} ({y0}–{y1}, {len(in_range)} steps)...")

                    if wb_name in ds_keys:
                        dims_check = list(ds[wb_name].attrs.get("_ARRAY_DIMENSIONS", []))
                        if "level" in dims_check and lvl_i is None:
                            raise ValueError(f"変数 '{wb_name}' は気圧面変数です。'{wb_name}@500' のように気圧面を指定してください。")
                        if "level" not in dims_check and lvl_i is not None:
                            raise ValueError(f"変数 '{wb_name}' は地上（単層）変数のため気圧面 @{level} は指定できません。")
                        field_span = _slice_zarr_variable(ds, wb_name, t_slice, lvl_i, scale, lats_raw, is_clim=False)
                        raw_unit = str(ds[wb_name].attrs.get("units", "") or "")
                        unit_str = raw_unit if (spec.unit == "raw" and raw_unit) else spec.unit
                    elif spec.derived == "wind_speed" and {"u_component_of_wind", "v_component_of_wind"} <= ds_keys:
                        u_f = _slice_zarr_variable(ds, "u_component_of_wind", t_slice, lvl_i, 1.0, lats_raw, is_clim=False)
                        v_f = _slice_zarr_variable(ds, "v_component_of_wind", t_slice, lvl_i, 1.0, lats_raw, is_clim=False)
                        field_span = np.sqrt(u_f * u_f + v_f * v_f).astype(np.float32)
                        unit_str = spec.unit
                    elif spec.derived == "10m_wind_speed" and {"10m_u_component_of_wind", "10m_v_component_of_wind"} <= ds_keys:
                        u_f = _slice_zarr_variable(ds, "10m_u_component_of_wind", t_slice, None, 1.0, lats_raw, is_clim=False)
                        v_f = _slice_zarr_variable(ds, "10m_v_component_of_wind", t_slice, None, 1.0, lats_raw, is_clim=False)
                        field_span = np.sqrt(u_f * u_f + v_f * v_f).astype(np.float32)
                        unit_str = spec.unit
                    else:
                        raise ValueError(f"WeatherBench 2 ERA5 Zarr に変数 '{wb_name}' が見つかりません。")

                    if derived_from is not None:
                        field_span = _maybe_regrid(field_span, lats_ns, lons_raw)

                    ts_span = all_ts_hours[in_range]
                    years_span = all_years[in_range]
                    for y in range(y0, y1 + 1):
                        ymask = years_span == y
                        if not np.any(ymask):
                            raise ValueError(f"年 {y} のデータが取得結果に含まれていません。")
                        fy = field_span[ymask]
                        save_var_year(work_dir, cid, y, fy, ts_span[ymask], spec, unit_str, resolution=res)
                        downloaded_vy += 1
                        downloaded_bytes += int(fy.nbytes)
            else:
                report(base_pct, f"キャッシュ再利用 ({res}): {vkey} ({len(years_requested)}年分スキップ)")

            c_state = clim_status(work_dir, cid, res)
            if c_state == "missing":
                assert clim is not None and lats_raw is not None and lons_raw is not None and lats_ns is not None
                report(base_pct + int(30 / max(1, n_vars)), f"1990–2019 気候値取得中 ({res}): {vkey}...")
                if wb_name in clim_keys:
                    c_lvl_i = lvl_i
                    if level is not None and c_lvl_i is None:
                        clim_lvls = np.asarray(clim["level"][:], dtype=np.int64)
                        lvl_matches = np.where(clim_lvls == level)[0]
                        if len(lvl_matches) == 0:
                            raise ValueError(f"気候値 Zarr に高度 {level} hPa が見つかりません。")
                        c_lvl_i = int(lvl_matches[0])
                    clim_4d = _slice_zarr_variable(clim, wb_name, None, c_lvl_i, scale, lats_raw, is_clim=True)
                    if derived_from is not None:
                        clim_4d = _maybe_regrid(clim_4d, lats_ns, lons_raw)
                    save_clim_wb2(work_dir, cid, clim_4d, spec, unit_str, resolution=res)
                    downloaded_bytes += int(clim_4d.nbytes)
                    c_state = "wb2_clim"
                else:
                    save_clim_empirical_marker(work_dir, cid, spec, unit_str, resolution=res)
                    c_state = "empirical"
            elif unit_str == "raw" and clim_meta_path(work_dir, cid, res).exists():
                try:
                    c_meta = json.loads(clim_meta_path(work_dir, cid, res).read_text(encoding="utf-8"))
                    if c_meta.get("unit"):
                        unit_str = str(c_meta["unit"])
                except Exception:
                    pass

            units_out.append(unit_str)
            cache_refs.append(
                {
                    "variable": vkey,
                    "cache_id": cid,
                    "unit": unit_str,
                    "clim_source": "wb2_clim" if c_state == "wb2_clim" else "empirical",
                }
            )

    # Assemble requested view from shared 6h cache & compute train-only stats
    report(86, f"共有キャッシュ ({res}) からパック統計量 (mean / std / diff_std) を算出中...")
    prog, static, ts_hours, clim_arr, _lats_ns, _lons_raw = assemble_from_cache(
        work_dir, cache_refs, years_requested, cfg.step_hours, resolution=res
    )
    n_times = len(ts_hours)
    if n_times < 16:
        raise ValueError(f"取得対象の時間ステップが少なすぎます ({n_times} 件)。年範囲を確認してください。")

    base_dt64 = np.datetime64("1959-01-01T00:00:00", "h")
    years_arr = (base_dt64 + ts_hours.astype("timedelta64[h]")).astype("datetime64[Y]").astype(int) + 1970

    train_mask = years_arr <= cfg.train_end_year
    if int(train_mask.sum()) < 8:
        cut = max(8, int(n_times * 0.7))
        train_mask = np.zeros(n_times, dtype=bool)
        train_mask[:cut] = True

    train_prog = prog[train_mask]
    diffs = train_prog[1:] - train_prog[:-1]

    mean = [float(train_prog[..., c].mean()) for c in range(n_vars)]
    std = [float(max(1e-5, train_prog[..., c].std())) for c in range(n_vars)]
    diff_mean = [float(diffs[..., c].mean()) for c in range(n_vars)]
    diff_std = [float(max(1e-5, diffs[..., c].std())) for c in range(n_vars)]

    pid = pack_name or pack_id_for_config(cfg)
    if not pid or pid in (".", "..") or "/" in pid or "\\" in pid or "\x00" in pid:
        raise ValueError(f"不正なデータパック名です: '{pid}'")
    ds_root = (work_dir / "datasets").resolve()
    ds_dir = (ds_root / pid).resolve()
    if not ds_dir.is_relative_to(ds_root) or ds_dir == ds_root:
        raise ValueError(f"不正なデータパック名です: '{pid}'")
    ds_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "variables": cfg.variables,
        "units": units_out,
        "mean": mean,
        "std": std,
        "diff_mean": diff_mean,
        "diff_std": diff_std,
        "train_samples": int(train_mask.sum()),
    }
    atomic_write_json(ds_dir / "stats.json", stats)

    val_mask = years_arr == cfg.val_year
    test_mask = years_arr > cfg.val_year
    if int(test_mask.sum()) < 24:
        t_cut = max(1, int(n_times * 0.85))
        test_mask = np.zeros(n_times, dtype=bool)
        test_mask[t_cut:] = True

    downloaded_mb = round(downloaded_bytes / (1024**2), 2)
    manifest = {
        "pack_id": pid,
        "mode": "real-era5",
        "storage": "cache-v1",
        "resolution_key": res,
        "cache_refs": cache_refs,
        "years": years_requested,
        "step_hours": int(cfg.step_hours),
        "cache_stats": {
            "reused_var_years": reused_vy,
            "downloaded_var_years": downloaded_vy,
            "downloaded_mb": downloaded_mb,
        },
        "source_zarr": zarr_uri,
        "climatology_zarr": clim_uri,
        "resolution": str(res_spec["label"]),
        "grid_shape": [lat_size, lon_size],
        "variables": cfg.variables,
        "units": units_out,
        "config": cfg.model_dump(),
        "n_times": n_times,
        "time_start": hours_to_iso(int(ts_hours[0])),
        "time_end": hours_to_iso(int(ts_hours[-1])),
        "split_counts": {
            "train": int(train_mask.sum()),
            "val": int(val_mask.sum()),
            "test": int(test_mask.sum()),
        },
        "size_mb": round((prog.nbytes + clim_arr.nbytes + static.nbytes) / (1024**2), 2),
        "disk_mb": 0.01,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_json(ds_dir / "manifest.json", manifest)
    if downloaded_vy == 0 and downloaded_mb == 0:
        report(100, f"完了（DL不要・キャッシュ再利用 {reused_vy}件, {res}）: {pid} ({n_times} ステップ)")
    else:
        report(100, f"完了（差分DL {downloaded_mb} MB / 再利用 {reused_vy}件, {res}）: {pid} ({n_times} ステップ)")
    return manifest


def list_local_packs(work_dir: Path) -> list[dict[str, Any]]:
    from .era5_cache import manifest_resolution_key, pack_has_arrays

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
                rk = manifest_resolution_key(m)
                m["resolution_key"] = rk
                spec = get_resolution_spec(rk)
                m.setdefault("grid_shape", [int(spec["lat_size"]), int(spec["lon_size"])])
                m["has_arrays"] = pack_has_arrays(work_dir, pid)
                packs.append(m)
            except Exception:
                continue
    return packs


def load_sample_field(work_dir: Path, pack_id: str, index: int, variable: str) -> dict[str, Any]:
    from .era5_cache import manifest_resolution_key, ts_year_path, var_year_path

    ds_dir = work_dir / "datasets" / pack_id
    mf_path = ds_dir / "manifest.json"
    if not mf_path.exists():
        raise FileNotFoundError(f"Real dataset pack '{pack_id}' not found")
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    res = manifest_resolution_key(manifest)
    variables: list[str] = manifest["variables"]
    units_list: list[str] = manifest.get("units") or []
    if variable not in variables:
        variable = variables[0]
    v_idx = variables.index(variable)

    if manifest.get("storage") == "cache-v1":
        years = sorted(int(y) for y in (manifest.get("years") or []))
        refs = manifest.get("cache_refs") or []
        if not years or v_idx >= len(refs):
            raise FileNotFoundError(f"Cache references missing in pack '{pack_id}'")
        cid = refs[v_idx]["cache_id"]
        step_hours = int(manifest.get("step_hours", manifest.get("config", {}).get("step_hours", 6)))
        stride = max(1, step_hours // 6)

        # Build year slice index without loading full array into RAM
        segments: list[tuple[int, int, int, int]] = []  # (year, first, t_len, n_out)
        offset = 0
        total_out = 0
        for y in years:
            tp = ts_year_path(work_dir, y, res)
            vp = var_year_path(work_dir, cid, y, res)
            if not tp.exists() or not vp.exists():
                raise FileNotFoundError(f"Cached shard missing for pack '{pack_id}' ({res}, {cid}, {y})")
            ts_y = np.load(tp, mmap_mode="r")
            t_len = int(len(ts_y))
            first = (-offset) % stride
            n_out = ((t_len - 1 - first) // stride + 1) if first < t_len else 0
            segments.append((y, first, t_len, n_out))
            offset += t_len
            total_out += n_out

        clamped = max(0, min(total_out - 1, int(index)))
        cur = 0
        field = None
        ts_val = 0
        for y, first, _t_len, n_out in segments:
            if clamped < cur + n_out:
                local_i = first + (clamped - cur) * stride
                arr_y = np.load(var_year_path(work_dir, cid, y, res), mmap_mode="r")
                ts_y = np.load(ts_year_path(work_dir, y, res), mmap_mode="r")
                field = np.asarray(arr_y[local_i], dtype=np.float32)
                ts_val = int(ts_y[local_i])
                break
            cur += n_out
        if field is None:
            raise FileNotFoundError(f"Sample index {index} out of range for pack '{pack_id}'")
        n_times = total_out
    else:
        prog_path = ds_dir / "prog.npy"
        if not prog_path.exists():
            raise FileNotFoundError(f"Real dataset pack '{pack_id}' not found")
        prog = np.load(prog_path, mmap_mode="r")
        ts = np.load(ds_dir / "timestamps.npy", mmap_mode="r")
        n_times = int(len(ts))
        clamped = max(0, min(n_times - 1, int(index)))
        field = np.asarray(prog[clamped, :, :, v_idx], dtype=np.float32)
        ts_val = int(ts[clamped])

    fmin = float(field.min())
    fmax = float(field.max())
    dec = 4 if (fmax - fmin) < 5.0 else 2
    if v_idx < len(units_list):
        unit = units_list[v_idx]
    else:
        try:
            unit = resolve_var_spec(variable).unit
        except ValueError:
            unit = ""
    return {
        "pack_id": pack_id,
        "resolution": res,
        "index": clamped,
        "n_times": n_times,
        "timestamp": hours_to_iso(ts_val),
        "variable": variable,
        "unit": unit,
        "lat_size": int(field.shape[0]),
        "lon_size": int(field.shape[1]),
        "min": fmin,
        "max": fmax,
        "field": np.round(field.reshape(-1), dec).tolist(),
    }
