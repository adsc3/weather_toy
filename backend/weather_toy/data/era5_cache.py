"""Shared per-(resolution, variable, year) 6-hour ERA5 local cache, local regridder & pack assembler."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..graph.schema import DatasetConfig, get_resolution_spec

if TYPE_CHECKING:
    from .wb2_fetcher import ResolvedVarSpec

_CACHE_LOCK = threading.RLock()
ALL_RESOLUTIONS: tuple[str, ...] = ("64x32", "128x64", "240x121")
_MIN_STEPS_PER_YEAR = 1456  # 364 days * 4 steps/day


def _res_key(resolution: str | None = None) -> str:
    return str(get_resolution_spec(resolution)["key"])


def _mb_per_var_year(resolution: str = "64x32") -> float:
    spec = get_resolution_spec(resolution)
    return round((1460 * int(spec["lat_size"]) * int(spec["lon_size"]) * 4) / (1024**2), 2)


def _mb_per_clim(resolution: str = "64x32") -> float:
    spec = get_resolution_spec(resolution)
    return round((4 * 366 * int(spec["lat_size"]) * int(spec["lon_size"]) * 4) / (1024**2), 2)


def _mb_static(resolution: str = "64x32") -> float:
    spec = get_resolution_spec(resolution)
    return round((6 * int(spec["lat_size"]) * int(spec["lon_size"]) * 4) / (1024**2), 2)


def cache_root(work_dir: Path, resolution: str = "64x32") -> Path:
    """Keep legacy `era5_cache/` path for 64x32 and isolate higher resolutions under `era5_cache/<res>/`."""
    rk = _res_key(resolution)
    if rk == "64x32":
        return work_dir / "era5_cache"
    return work_dir / "era5_cache" / rk


def target_lat_lon_for_resolution(resolution: str) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical (latitudes N->S, longitudes 0..360) 1D float32 arrays for a resolution."""
    spec = get_resolution_spec(resolution)
    n_lat = int(spec["lat_size"])
    n_lon = int(spec["lon_size"])
    if spec["has_poles"]:
        lats = np.linspace(90.0, -90.0, n_lat, dtype=np.float32)
    else:
        half = 90.0 / n_lat
        lats = np.linspace(90.0 - half, -90.0 + half, n_lat, dtype=np.float32)
    lons = np.linspace(0.0, 360.0 * (n_lon - 1) / n_lon, n_lon, dtype=np.float32)
    return lats, lons


def regrid_equiangular(
    arr: np.ndarray,
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    dst_lats: np.ndarray,
    dst_lons: np.ndarray,
) -> np.ndarray:
    """Fast pure-NumPy separable bilinear regridding on trailing (..., lat, lon) axes.

    Supports periodic longitude wrap (0° <-> 360°) and N->S or S->N latitude ordering.
    Preserves constant fields exactly and supports 2D/3D/4D arrays.
    """
    orig_shape = arr.shape
    h_in, w_in = int(orig_shape[-2]), int(orig_shape[-1])
    h_out, w_out = int(len(dst_lats)), int(len(dst_lons))
    if h_in == h_out and w_in == w_out:
        return np.ascontiguousarray(arr, dtype=np.float32)

    src_lat_f = np.asarray(src_lats, dtype=np.float64)
    lat_desc = bool(src_lat_f[0] > src_lat_f[-1])
    src_lat_asc = src_lat_f[::-1] if lat_desc else src_lat_f

    dst_lat_f = np.asarray(dst_lats, dtype=np.float64)
    clamped_lat = np.clip(dst_lat_f, src_lat_asc[0], src_lat_asc[-1])
    idx_hi = np.clip(np.searchsorted(src_lat_asc, clamped_lat, side="right"), 1, h_in - 1)
    idx_lo = idx_hi - 1
    denom_lat = np.maximum(1e-12, src_lat_asc[idx_hi] - src_lat_asc[idx_lo])
    w_hi_lat = (clamped_lat - src_lat_asc[idx_lo]) / denom_lat
    w_lo_lat = 1.0 - w_hi_lat

    if lat_desc:
        i_lo = (h_in - 1) - idx_lo
        i_hi = (h_in - 1) - idx_hi
    else:
        i_lo = idx_lo
        i_hi = idx_hi

    src_lon_f = np.mod(np.asarray(src_lons, dtype=np.float64), 360.0)
    dst_lon_f = np.mod(np.asarray(dst_lons, dtype=np.float64), 360.0)
    ext_lon = np.concatenate([src_lon_f, [src_lon_f[0] + 360.0]])
    q_lon = np.where(dst_lon_f < src_lon_f[0], dst_lon_f + 360.0, dst_lon_f)
    j_hi_ext = np.clip(np.searchsorted(ext_lon, q_lon, side="right"), 1, w_in)
    j_lo = j_hi_ext - 1
    denom_lon = np.maximum(1e-12, ext_lon[j_hi_ext] - ext_lon[j_lo])
    w_hi_lon = (q_lon - ext_lon[j_lo]) / denom_lon
    w_lo_lon = 1.0 - w_hi_lon
    j_hi = j_hi_ext % w_in

    flat = np.asarray(arr, dtype=np.float32).reshape(-1, h_in, w_in)
    w_lo_lat_32 = w_lo_lat.astype(np.float32)[None, :, None]
    w_hi_lat_32 = w_hi_lat.astype(np.float32)[None, :, None]
    tmp = flat[:, i_lo, :] * w_lo_lat_32 + flat[:, i_hi, :] * w_hi_lat_32

    w_lo_lon_32 = w_lo_lon.astype(np.float32)[None, None, :]
    w_hi_lon_32 = w_hi_lon.astype(np.float32)[None, None, :]
    out = tmp[:, :, j_lo] * w_lo_lon_32 + tmp[:, :, j_hi] * w_hi_lon_32
    return np.ascontiguousarray(out.reshape(*orig_shape[:-2], h_out, w_out), dtype=np.float32)


def _scale_tag(scale: float) -> str:
    if abs(scale - 1.0) < 1e-12:
        return ""
    return f"_s{scale:.6g}".replace(".", "p").replace("-", "m").replace("+", "")


def cache_id_for_spec(spec: "ResolvedVarSpec") -> str:
    """Canonical cache ID shared across shorthand (Z500) and raw (geopotential@500) if scale matches."""
    base = re.sub(r"[^a-z0-9_]+", "_", spec.wb2_name.lower()).strip("_")
    lvl_part = f"_l{spec.level}" if spec.level is not None else "_sfc"
    return f"{base}{lvl_part}{_scale_tag(spec.scale)}"


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex[:6]}.tmp.npy")
    try:
        with tmp.open("wb") as fh:
            np.save(fh, arr)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _static_paths(work_dir: Path, resolution: str = "64x32") -> tuple[Path, Path, Path]:
    sdir = cache_root(work_dir, resolution) / "static"
    return sdir / "static.npy", sdir / "latitudes.npy", sdir / "longitudes.npy"


def static_is_cached(work_dir: Path, resolution: str = "64x32") -> bool:
    p_s, p_lat, p_lon = _static_paths(work_dir, resolution)
    return p_s.exists() and p_lat.exists() and p_lon.exists()


def save_static_cache(
    work_dir: Path,
    static: np.ndarray,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    resolution: str = "64x32",
) -> None:
    with _CACHE_LOCK:
        p_s, p_lat, p_lon = _static_paths(work_dir, resolution)
        atomic_save_npy(p_s, np.ascontiguousarray(static, dtype=np.float32))
        atomic_save_npy(p_lat, np.ascontiguousarray(latitudes, dtype=np.float32))
        atomic_save_npy(p_lon, np.ascontiguousarray(longitudes, dtype=np.float32))


def load_static_cache(
    work_dir: Path, resolution: str = "64x32"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_s, p_lat, p_lon = _static_paths(work_dir, resolution)
    return (
        np.load(p_s).astype(np.float32),
        np.load(p_lat).astype(np.float32),
        np.load(p_lon).astype(np.float32),
    )


def var_year_path(work_dir: Path, cid: str, year: int, resolution: str = "64x32") -> Path:
    return cache_root(work_dir, resolution) / "vars" / cid / f"{year}.npy"


def var_meta_path(work_dir: Path, cid: str, resolution: str = "64x32") -> Path:
    return cache_root(work_dir, resolution) / "vars" / cid / "meta.json"


def ts_year_path(work_dir: Path, year: int, resolution: str = "64x32") -> Path:
    return cache_root(work_dir, resolution) / "timestamps" / f"{year}.npy"


def clim_npy_path(work_dir: Path, cid: str, resolution: str = "64x32") -> Path:
    return cache_root(work_dir, resolution) / "clim" / f"{cid}.npy"


def clim_meta_path(work_dir: Path, cid: str, resolution: str = "64x32") -> Path:
    return cache_root(work_dir, resolution) / "clim" / f"{cid}.json"


def has_var_year(work_dir: Path, cid: str, year: int, resolution: str = "64x32") -> bool:
    return (
        var_year_path(work_dir, cid, year, resolution).exists()
        and ts_year_path(work_dir, year, resolution).exists()
    )


def _write_var_meta(
    work_dir: Path, cid: str, spec: "ResolvedVarSpec", unit: str, resolution: str = "64x32"
) -> None:
    meta_p = var_meta_path(work_dir, cid, resolution)
    meta = {
        "cache_id": cid,
        "canonical_key": spec.key,
        "wb2_name": spec.wb2_name,
        "level": spec.level,
        "scale": spec.scale,
        "unit": unit,
        "resolution": _res_key(resolution),
    }
    atomic_write_json(meta_p, meta)


def save_var_year(
    work_dir: Path,
    cid: str,
    year: int,
    field_3d: np.ndarray,
    ts_year: np.ndarray,
    spec: "ResolvedVarSpec",
    unit: str,
    resolution: str = "64x32",
) -> None:
    with _CACHE_LOCK:
        tp = ts_year_path(work_dir, year, resolution)
        if not tp.exists():
            atomic_save_npy(tp, np.ascontiguousarray(ts_year, dtype=np.int64))
        atomic_save_npy(
            var_year_path(work_dir, cid, year, resolution),
            np.ascontiguousarray(field_3d, dtype=np.float32),
        )
        if not var_meta_path(work_dir, cid, resolution).exists():
            _write_var_meta(work_dir, cid, spec, unit, resolution=resolution)


def clim_status(
    work_dir: Path, cid: str, resolution: str = "64x32"
) -> Literal["missing", "wb2_clim", "empirical"]:
    cp = clim_npy_path(work_dir, cid, resolution)
    mp = clim_meta_path(work_dir, cid, resolution)
    if cp.exists():
        return "wb2_clim"
    if mp.exists():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
            if meta.get("source") == "empirical":
                return "empirical"
        except Exception:
            return "missing"
    return "missing"


def save_clim_wb2(
    work_dir: Path,
    cid: str,
    clim_4d: np.ndarray,
    spec: "ResolvedVarSpec",
    unit: str,
    resolution: str = "64x32",
) -> None:
    with _CACHE_LOCK:
        atomic_save_npy(
            clim_npy_path(work_dir, cid, resolution),
            np.ascontiguousarray(clim_4d, dtype=np.float32),
        )
        atomic_write_json(
            clim_meta_path(work_dir, cid, resolution),
            {
                "source": "wb2_clim",
                "unit": unit,
                "scale": spec.scale,
                "wb2_name": spec.wb2_name,
                "level": spec.level,
                "resolution": _res_key(resolution),
            },
        )


def save_clim_empirical_marker(
    work_dir: Path,
    cid: str,
    spec: "ResolvedVarSpec",
    unit: str,
    resolution: str = "64x32",
) -> None:
    with _CACHE_LOCK:
        atomic_write_json(
            clim_meta_path(work_dir, cid, resolution),
            {
                "source": "empirical",
                "unit": unit,
                "scale": spec.scale,
                "wb2_name": spec.wb2_name,
                "level": spec.level,
                "resolution": _res_key(resolution),
            },
        )


def load_clim_wb2(work_dir: Path, cid: str, resolution: str = "64x32") -> np.ndarray:
    return np.load(clim_npy_path(work_dir, cid, resolution)).astype(np.float32)


def _years_from_hours(ts_hours: np.ndarray) -> np.ndarray:
    base_dt64 = np.datetime64("1959-01-01T00:00:00", "h")
    return (base_dt64 + ts_hours.astype("timedelta64[h]")).astype("datetime64[Y]").astype(int) + 1970


def group_contiguous_years(years: list[int]) -> list[tuple[int, int]]:
    """Group sorted years into contiguous (start_year, end_year) spans."""
    if not years:
        return []
    uniq = sorted(set(int(y) for y in years))
    groups: list[tuple[int, int]] = []
    start = prev = uniq[0]
    for y in uniq[1:]:
        if y == prev + 1:
            prev = y
        else:
            groups.append((start, prev))
            start = prev = y
    groups.append((start, prev))
    return groups


def manifest_resolution_key(manifest: dict[str, Any]) -> str:
    rk = manifest.get("resolution_key") or (manifest.get("config") or {}).get("resolution")
    if rk:
        return _res_key(str(rk))
    gs = manifest.get("grid_shape")
    if isinstance(gs, list) and len(gs) == 2:
        if gs == [64, 128]:
            return "128x64"
        if gs == [121, 240]:
            return "240x121"
    return "64x32"


def backfill_cache_from_legacy_packs(work_dir: Path) -> int:
    """Ingest existing legacy 6h dataset packs into era5_cache without re-downloading from GCS.

    Uses a fast Path.exists() check so prog.npy is never opened once already backfilled.
    """
    from .wb2_fetcher import resolve_var_spec

    ds_root = work_dir / "datasets"
    if not ds_root.exists():
        return 0

    added = 0
    with _CACHE_LOCK:
        for d in sorted(ds_root.iterdir()):
            if not d.is_dir():
                continue
            mf_path = d / "manifest.json"
            if not mf_path.exists():
                continue
            try:
                manifest = json.loads(mf_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if manifest.get("storage") == "cache-v1":
                continue

            res = manifest_resolution_key(manifest)
            p_prog = d / "prog.npy"
            p_clim = d / "climatology.npy"
            p_static = d / "static.npy"
            p_ts = d / "timestamps.npy"
            p_lat = d / "latitudes.npy"
            p_lon = d / "longitudes.npy"
            if not all(p.exists() for p in (p_prog, p_clim, p_static, p_ts, p_lat, p_lon)):
                continue

            if not static_is_cached(work_dir, res):
                try:
                    save_static_cache(
                        work_dir,
                        np.load(p_static).astype(np.float32),
                        np.load(p_lat).astype(np.float32),
                        np.load(p_lon).astype(np.float32),
                        resolution=res,
                    )
                    added += 1
                except Exception:
                    pass

            cfg = manifest.get("config") or {}
            if int(cfg.get("step_hours", 6)) != 6:
                continue

            variables: list[str] = manifest.get("variables") or []
            units_list: list[str] = manifest.get("units") or []
            if not variables:
                continue
            try:
                specs = [resolve_var_spec(v) for v in variables]
            except ValueError:
                continue
            cids = [cache_id_for_spec(s) for s in specs]

            start_y = cfg.get("start_year")
            end_y = cfg.get("end_year")
            if isinstance(start_y, int) and isinstance(end_y, int) and end_y >= start_y:
                expected_years = list(range(start_y, end_y + 1))
                all_present = all(
                    clim_status(work_dir, cid, res) != "missing"
                    and all(has_var_year(work_dir, cid, y, res) for y in expected_years)
                    for cid in cids
                )
                if all_present:
                    continue

            try:
                ts = np.load(p_ts, mmap_mode="r")
                years_arr = _years_from_hours(np.asarray(ts, dtype=np.int64))
                unique_years = sorted(int(y) for y in np.unique(years_arr))
                valid_years = [y for y in unique_years if int(np.sum(years_arr == y)) >= _MIN_STEPS_PER_YEAR]

                need_any = any(
                    clim_status(work_dir, cid, res) == "missing"
                    or any(not has_var_year(work_dir, cid, y, res) for y in valid_years)
                    for cid in cids
                )
                if not need_any:
                    continue

                prog = np.load(p_prog, mmap_mode="r")
                clim = np.load(p_clim, mmap_mode="r")
                ts_mem = np.asarray(ts, dtype=np.int64)
                for vi, (spec, cid) in enumerate(zip(specs, cids)):
                    unit = units_list[vi] if vi < len(units_list) else spec.unit
                    for y in valid_years:
                        if not has_var_year(work_dir, cid, y, res):
                            mask = years_arr == y
                            field_y = np.asarray(prog[mask, :, :, vi], dtype=np.float32)
                            ts_y = ts_mem[mask]
                            save_var_year(work_dir, cid, y, field_y, ts_y, spec, unit, resolution=res)
                            added += 1
                    if clim_status(work_dir, cid, res) == "missing":
                        clim_v = np.asarray(clim[..., vi], dtype=np.float32)
                        save_clim_wb2(work_dir, cid, clim_v, spec, unit, resolution=res)
                        added += 1
            except Exception:
                continue
    return added


def pack_has_arrays(work_dir: Path, pack_id: str) -> bool:
    ds_dir = work_dir / "datasets" / pack_id
    mf_path = ds_dir / "manifest.json"
    if not mf_path.exists():
        return False
    try:
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    except Exception:
        return False

    if manifest.get("storage") == "cache-v1":
        res = manifest_resolution_key(manifest)
        if not (ds_dir / "stats.json").exists():
            return False
        if not static_is_cached(work_dir, res):
            return False
        years = manifest.get("years") or []
        refs = manifest.get("cache_refs") or []
        if not years or not refs:
            return False
        for ref in refs:
            cid = ref.get("cache_id")
            if not cid:
                return False
            for y in years:
                if not has_var_year(work_dir, cid, int(y), res):
                    return False
            if (
                ref.get("clim_source", "wb2_clim") == "wb2_clim"
                and not clim_npy_path(work_dir, cid, res).exists()
            ):
                return False
        return True

    return (ds_dir / "prog.npy").exists() and (ds_dir / "climatology.npy").exists()


def inspect_cache_plan(cfg: DatasetConfig, work_dir: Path) -> dict[str, Any]:
    """Compute cache hit vs delta-download plan for a DatasetConfig (supports local 240x121 -> 128x64 reuse)."""
    from .wb2_fetcher import pack_id_for_config, resolve_var_spec

    backfill_cache_from_legacy_packs(work_dir)
    res_spec = get_resolution_spec(cfg.resolution)
    res = str(res_spec["key"])
    derived_from: str | None = res_spec.get("derived_from")
    dl_res = derived_from or res

    specs = [resolve_var_spec(v) for v in cfg.variables]
    years = list(range(int(cfg.start_year), int(cfg.end_year) + 1))

    s_direct = static_is_cached(work_dir, res)
    s_derived = bool(derived_from and static_is_cached(work_dir, derived_from))
    s_cached = s_direct or s_derived

    total_vy = len(specs) * len(years)
    hit_vy = 0
    regrid_hit_vy = 0
    missing_vy = 0
    missing_clims = 0
    needs_local_regrid = (not s_direct) and s_derived
    missing_details: list[dict[str, Any]] = []
    seen_missing_cids: set[str] = set()
    seen_missing_clims: set[str] = set()

    for vkey, spec in zip(cfg.variables, specs):
        cid = cache_id_for_spec(spec)
        c_years: list[int] = []
        m_years: list[int] = []
        for y in years:
            if has_var_year(work_dir, cid, y, res):
                c_years.append(y)
            elif derived_from and has_var_year(work_dir, cid, y, derived_from):
                c_years.append(y)
                regrid_hit_vy += 1
                needs_local_regrid = True
            else:
                m_years.append(y)

        c_state = clim_status(work_dir, cid, res)
        if c_state == "missing" and derived_from:
            parent_c = clim_status(work_dir, cid, derived_from)
            if parent_c != "missing":
                c_state = parent_c
                needs_local_regrid = True

        hit_vy += len(c_years)
        missing_vy += len(m_years)
        clim_ok = c_state != "missing"
        if not clim_ok and cid not in seen_missing_clims:
            missing_clims += 1
            seen_missing_clims.add(cid)

        for y in m_years:
            seen_missing_cids.add(f"{cid}:{y}")

        if m_years or not clim_ok:
            missing_details.append(
                {
                    "variable": vkey,
                    "cache_id": cid,
                    "cached_years": c_years,
                    "missing_years": m_years,
                    "clim_cached": clim_ok,
                    "clim_state": c_state,
                }
            )

    unique_missing_vy = len(seen_missing_cids)
    missing_mb = round(
        unique_missing_vy * _mb_per_var_year(dl_res)
        + missing_clims * _mb_per_clim(dl_res)
        + (0.0 if s_cached else _mb_static(dl_res)),
        1,
    )
    all_ready = (missing_vy == 0) and (missing_clims == 0) and s_cached
    delta_eta_sec = 1 if all_ready else max(4, int(missing_mb * 0.085))
    pid = pack_id_for_config(cfg)
    pack_exists = pack_has_arrays(work_dir, pid)

    return {
        "resolution": res,
        "derived_from": derived_from,
        "pack_id": pid,
        "pack_exists": pack_exists,
        "years": years,
        "static_cached": s_cached,
        "static_direct_cached": s_direct,
        "total_var_years": total_vy,
        "hit_var_years": hit_vy,
        "regrid_hit_var_years": regrid_hit_vy,
        "needs_local_regrid": needs_local_regrid,
        "missing_var_years": missing_vy,
        "unique_missing_var_years": unique_missing_vy,
        "missing_clims": missing_clims,
        "missing_mb": missing_mb,
        "all_ready": all_ready,
        "delta_eta_sec": delta_eta_sec,
        "missing_details": missing_details,
    }


def _year_list_for_var(work_dir: Path, cid: str, resolution: str = "64x32") -> list[int]:
    vdir = cache_root(work_dir, resolution) / "vars" / cid
    if not vdir.exists():
        return []
    years: list[int] = []
    for p in vdir.glob("*.npy"):
        if p.stem.isdigit():
            y = int(p.stem)
            if ts_year_path(work_dir, y, resolution).exists():
                years.append(y)
    return sorted(years)


def _inventory_for_resolution(work_dir: Path, resolution: str) -> dict[str, Any]:
    res = _res_key(resolution)
    root = cache_root(work_dir, res)
    s_cached = static_is_cached(work_dir, res)
    entries: list[dict[str, Any]] = []
    var_years_map: dict[str, list[int]] = {}
    total_bytes = 0

    if s_cached:
        for p in _static_paths(work_dir, res):
            total_bytes += p.stat().st_size

    ts_dir = root / "timestamps"
    if ts_dir.exists():
        for p in ts_dir.glob("*.npy"):
            if p.stem.isdigit():
                total_bytes += p.stat().st_size

    vars_dir = root / "vars"
    if vars_dir.exists():
        for vdir in sorted(vars_dir.iterdir()):
            if not vdir.is_dir():
                continue
            cid = vdir.name
            years = _year_list_for_var(work_dir, cid, res)
            meta: dict[str, Any] = {}
            mp = vdir / "meta.json"
            if mp.exists():
                try:
                    meta = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}

            v_bytes = 0
            for y in years:
                yp = vdir / f"{y}.npy"
                if yp.exists():
                    v_bytes += yp.stat().st_size

            c_state = clim_status(work_dir, cid, res)
            cp = clim_npy_path(work_dir, cid, res)
            if cp.exists():
                v_bytes += cp.stat().st_size

            total_bytes += v_bytes
            ckey = str(meta.get("canonical_key") or cid)
            entry = {
                "cache_id": cid,
                "canonical_key": ckey,
                "wb2_name": str(meta.get("wb2_name") or ""),
                "level": meta.get("level"),
                "unit": str(meta.get("unit") or ""),
                "years": years,
                "has_clim": c_state != "missing",
                "clim_source": c_state,
                "size_mb": round(v_bytes / (1024**2), 2),
                "resolution": res,
            }
            entries.append(entry)
            if years:
                var_years_map[ckey] = years
                var_years_map[ckey.upper()] = years
                var_years_map[cid] = years

    return {
        "resolution": res,
        "static_cached": s_cached,
        "entries": entries,
        "var_years_map": var_years_map,
        "total_size_mb": round(total_bytes / (1024**2), 2),
    }


def get_cache_inventory(work_dir: Path, resolution: str | None = None) -> dict[str, Any]:
    """Summarize cached ERA5 variables, years, and disk usage across resolutions."""
    backfill_cache_from_legacy_packs(work_dir)
    by_resolution = {r: _inventory_for_resolution(work_dir, r) for r in ALL_RESOLUTIONS}
    active_key = _res_key(resolution) if resolution else "64x32"
    active = by_resolution[active_key]
    all_total_mb = round(sum(float(v["total_size_mb"]) for v in by_resolution.values()), 2)
    return {
        "resolution": active_key,
        "static_cached": active["static_cached"],
        "entries": active["entries"],
        "var_years_map": active["var_years_map"],
        "total_size_mb": active["total_size_mb"],
        "all_resolutions_total_mb": all_total_mb,
        "by_resolution": by_resolution,
    }


def assemble_from_cache(
    work_dir: Path,
    cache_refs: list[dict[str, Any]],
    years: list[int],
    step_hours: int,
    resolution: str = "64x32",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble (prog, static, timestamps, climatology, latitudes, longitudes) from era5_cache."""
    from .wb2_fetcher import _empirical_climatology, hours_to_doy_hour

    res = _res_key(resolution)
    stride = max(1, int(step_hours) // 6)
    static, latitudes, longitudes = load_static_cache(work_dir, res)
    lat_size, lon_size = int(static.shape[0]), int(static.shape[1])
    sorted_years = sorted(int(y) for y in years)

    ts_parts = [np.load(ts_year_path(work_dir, y, res)).astype(np.int64) for y in sorted_years]
    ts_full = np.concatenate(ts_parts, axis=0)
    ts_out = np.ascontiguousarray(ts_full[::stride], dtype=np.int64)
    n_times = len(ts_out)
    n_vars = len(cache_refs)

    prog = np.empty((n_times, lat_size, lon_size, n_vars), dtype=np.float32)
    clim_arr = np.empty((4, 366, lat_size, lon_size, n_vars), dtype=np.float32)

    doy_arr: np.ndarray | None = None
    hr_arr: np.ndarray | None = None

    for vi, ref in enumerate(cache_refs):
        cid = ref["cache_id"]
        offset = 0
        out_pos = 0
        for y in sorted_years:
            arr_y = np.load(var_year_path(work_dir, cid, y, res), mmap_mode="r")
            t_len = int(arr_y.shape[0])
            first = (-offset) % stride
            if first < t_len:
                sliced = np.asarray(arr_y[first::stride], dtype=np.float32)
                take = int(sliced.shape[0])
                prog[out_pos : out_pos + take, :, :, vi] = sliced
                out_pos += take
            offset += t_len

        c_src = ref.get("clim_source", "wb2_clim")
        if c_src == "wb2_clim" and clim_npy_path(work_dir, cid, res).exists():
            clim_arr[..., vi] = load_clim_wb2(work_dir, cid, res)
        else:
            if doy_arr is None or hr_arr is None:
                doy_arr, hr_arr = hours_to_doy_hour(ts_out)
            clim_arr[..., vi] = _empirical_climatology(prog[..., vi], doy_arr, hr_arr)

    return prog, static, ts_out, clim_arr, latitudes, longitudes


def clear_cache_entries(
    work_dir: Path,
    cache_id: str | None = None,
    force: bool = False,
    resolution: str | None = None,
) -> dict[str, Any]:
    """Delete one cached variable or resolution cache unless referenced by active cache-v1 packs."""
    target_res = _res_key(resolution) if resolution else None
    ds_root = work_dir / "datasets"
    referencing: dict[str, list[str]] = {}
    if ds_root.exists():
        for d in ds_root.iterdir():
            mf_p = d / "manifest.json"
            if not (d.is_dir() and mf_p.exists()):
                continue
            try:
                mf = json.loads(mf_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if mf.get("storage") != "cache-v1":
                continue
            mf_res = manifest_resolution_key(mf)
            if target_res is not None and mf_res != target_res:
                continue
            pid = mf.get("pack_id") or d.name
            for ref in mf.get("cache_refs") or []:
                cid = str(ref.get("cache_id") or "")
                if not cid:
                    continue
                if cache_id is None or cid == cache_id:
                    referencing.setdefault(pid, []).append(cid)

    if referencing and not force:
        raise RuntimeError(
            f"以下のキャッシュ参照パックで使用中のため削除できません: {', '.join(sorted(referencing))}"
        )

    if cache_id is not None:
        if (
            not cache_id
            or cache_id in (".", "..")
            or "/" in cache_id
            or "\\" in cache_id
            or "\x00" in cache_id
        ):
            raise ValueError(f"不正な cache_id です: '{cache_id}'")

    with _CACHE_LOCK:
        if cache_id is not None:
            res_list = [target_res] if target_res is not None else ["64x32"]
            for r in res_list:
                vars_root = (cache_root(work_dir, r) / "vars").resolve()
                vdir = (vars_root / cache_id).resolve()
                if not vdir.is_relative_to(vars_root) or vdir == vars_root:
                    raise ValueError(f"不正な cache_id です: '{cache_id}'")
                if vdir.exists():
                    shutil.rmtree(vdir)
                clim_root = (cache_root(work_dir, r) / "clim").resolve()
                for cp in (clim_npy_path(work_dir, cache_id, r), clim_meta_path(work_dir, cache_id, r)):
                    cp_res = cp.resolve()
                    if not cp_res.is_relative_to(clim_root):
                        raise ValueError(f"不正な cache_id です: '{cache_id}'")
                    if cp_res.exists():
                        cp_res.unlink()
            return {"status": "deleted", "cache_id": cache_id, "resolution": target_res or "64x32"}

        if target_res is None:
            root = work_dir / "era5_cache"
            if root.exists():
                shutil.rmtree(root)
            return {"status": "cleared", "resolution": "all"}

        root = cache_root(work_dir, target_res)
        if target_res == "64x32":
            for sub in ("static", "timestamps", "vars", "clim"):
                p = root / sub
                if p.exists():
                    shutil.rmtree(p)
        elif root.exists():
            shutil.rmtree(root)
        return {"status": "cleared", "resolution": target_res}
