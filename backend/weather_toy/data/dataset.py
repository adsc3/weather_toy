"""In-memory PyTorch Dataset and granular Static/Forcing generator for 64x32 ERA5 data packs."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from ..graph.schema import LAT_SIZE, LON_SIZE, STATIC_FEATURE_SLICES
from .wb2_fetcher import EPOCH_1959, hours_to_doy_hour


def compute_forcing_grid(
    hours_since_1959: int, lat_size: int = LAT_SIZE, lon_size: int = LON_SIZE
) -> np.ndarray:
    """Build [Lat, Lon, 4] legacy forcing tensor: sin/cos(doy), sin/cos(hour)."""
    t = EPOCH_1959 + dt.timedelta(hours=int(hours_since_1959))
    doy = t.timetuple().tm_yday
    hr = t.hour
    a_doy = 2.0 * np.pi * (doy - 1) / 365.25
    a_hr = 2.0 * np.pi * hr / 24.0
    vec = np.array([np.sin(a_doy), np.cos(a_doy), np.sin(a_hr), np.cos(a_hr)], dtype=np.float32)
    return np.broadcast_to(vec, (lat_size, lon_size, 4)).copy()


def build_forcing_batch(ts_hours: np.ndarray) -> np.ndarray:
    """Vectorized [T, 4] forcing values: [sin_doy, cos_doy, sin_hour, cos_hour]."""
    doy, hr = hours_to_doy_hour(ts_hours)
    a_doy = 2.0 * np.pi * (doy.astype(np.float32) - 1.0) / 365.25
    a_hr = 2.0 * np.pi * hr.astype(np.float32) / 24.0
    return np.stack([np.sin(a_doy), np.cos(a_doy), np.sin(a_hr), np.cos(a_hr)], axis=-1).astype(np.float32)


def compute_toa_solar_batch(
    doy: np.ndarray,
    hour: np.ndarray,
    latitudes_deg: np.ndarray,
    longitudes_deg: np.ndarray,
) -> np.ndarray:
    """Compute normalized Top-of-Atmosphere solar insolation cos(zenith)+ in [0, 1].

    Returns shape [T, Lat, Lon] float32.
    """
    # Solar declination (radians): -23.44 deg at Dec 21 (doy ~355)
    decl = np.deg2rad(-23.44) * np.cos(2.0 * np.pi * (doy.astype(np.float32) + 10.0) / 365.25)  # [T]
    sin_d = np.sin(decl)[:, None, None]
    cos_d = np.cos(decl)[:, None, None]

    lat_rad = np.deg2rad(latitudes_deg.astype(np.float32))[None, :, None]  # [1, Lat, 1]
    lon_rad = np.deg2rad(longitudes_deg.astype(np.float32))[None, None, :]  # [1, 1, Lon]

    # Local solar hour angle (0 at local solar noon)
    utc_angle = (hour.astype(np.float32)[:, None, None] - 12.0) * (np.pi / 12.0)
    hour_angle = utc_angle + lon_rad  # [T, 1, Lon]

    cos_zenith = np.sin(lat_rad) * sin_d + np.cos(lat_rad) * cos_d * np.cos(hour_angle)
    return np.clip(cos_zenith, 0.0, 1.0).astype(np.float32)


class ERA5Pack:
    """Loaded in-memory ERA5 local data pack for fast training & verification."""

    def __init__(self, ds_dir: Path) -> None:
        from .era5_cache import assemble_from_cache, manifest_resolution_key

        self.ds_dir = ds_dir
        self.manifest: dict[str, Any] = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
        self.stats: dict[str, Any] = json.loads((ds_dir / "stats.json").read_text(encoding="utf-8"))
        self.resolution: str = manifest_resolution_key(self.manifest)
        if self.manifest.get("storage") == "cache-v1":
            work_dir = ds_dir.parent.parent
            step_h = int(self.manifest.get("step_hours", self.manifest["config"]["step_hours"]))
            (
                self.prog,
                self.static,
                self.timestamps,
                self.climatology,
                self.latitudes,
                self.longitudes,
            ) = assemble_from_cache(
                work_dir,
                self.manifest["cache_refs"],
                self.manifest["years"],
                step_h,
                resolution=self.resolution,
            )
        else:
            self.prog = np.load(ds_dir / "prog.npy").astype(np.float32)  # [T, Lat, Lon, C]
            self.static = np.load(ds_dir / "static.npy").astype(np.float32)  # [Lat, Lon, 6]
            self.timestamps = np.load(ds_dir / "timestamps.npy").astype(np.int64)  # [T]
            self.climatology = np.load(ds_dir / "climatology.npy").astype(np.float32)  # [4, 366, Lat, Lon, C]
            self.latitudes = np.load(ds_dir / "latitudes.npy").astype(np.float32)  # [Lat] N->S
            self.longitudes = np.load(ds_dir / "longitudes.npy").astype(np.float32)  # [Lon]

        self.lat_size: int = int(self.prog.shape[1])
        self.lon_size: int = int(self.prog.shape[2])
        self.variables: list[str] = self.manifest["variables"]
        self.units: list[str] = self.manifest["units"]
        self.step_hours: int = int(self.manifest["config"]["step_hours"])
        self.mean = np.array(self.stats["mean"], dtype=np.float32)
        self.std = np.array(self.stats["std"], dtype=np.float32)
        self.diff_std = np.array(self.stats["diff_std"], dtype=np.float32)
        self.prog_norm = (self.prog - self.mean) / self.std
        self.forcing_vec = build_forcing_batch(self.timestamps)  # [T, 4]
        self.doy, self.hour = hours_to_doy_hour(self.timestamps)
        self._toa_solar: np.ndarray | None = None

        # Year-based split indices
        base_dt64 = np.datetime64("1959-01-01T00:00:00", "h")
        years = (base_dt64 + self.timestamps.astype("timedelta64[h]")).astype("datetime64[Y]").astype(int) + 1970
        train_end = int(self.manifest["config"]["train_end_year"])
        val_year = int(self.manifest["config"]["val_year"])

        self.train_idx = np.where(years <= train_end)[0]
        self.val_idx = np.where(years == val_year)[0]
        self.test_idx = np.where(years > val_year)[0]

        # Graceful fallbacks for very short user-chosen date ranges (e.g. 2-3 years)
        n = len(self.timestamps)
        if len(self.train_idx) < 32 or len(self.test_idx) < 28:
            c1 = int(n * 0.70)
            c2 = int(n * 0.82)
            self.train_idx = np.arange(0, c1)
            self.val_idx = np.arange(c1, c2)
            self.test_idx = np.arange(c2, n)
        elif len(self.val_idx) < 16:
            cut = max(16, int(len(self.train_idx) * 0.88))
            self.val_idx = self.train_idx[cut:]
            self.train_idx = self.train_idx[:cut]

    @property
    def toa_solar(self) -> np.ndarray:
        """Lazily computed [T, Lat, Lon] Top-of-Atmosphere normalized solar insolation."""
        if self._toa_solar is None:
            self._toa_solar = compute_toa_solar_batch(
                self.doy, self.hour, self.latitudes, self.longitudes
            )
        return self._toa_solar

    def select_static(self, features: list[str]) -> np.ndarray:
        """Slice selected static channels from [Lat, Lon, 6] -> [Lat, Lon, C_s]."""
        cols: list[int] = []
        for k in features:
            cols.extend(STATIC_FEATURE_SLICES.get(k, []))
        if not cols:
            return np.zeros((self.lat_size, self.lon_size, 0), dtype=np.float32)
        return np.ascontiguousarray(self.static[:, :, cols], dtype=np.float32)

    def build_forcing_seq(self, start_idx: int, k_steps: int, features: list[str]) -> np.ndarray:
        """Build forcing tensor for indices [start_idx .. start_idx + k_steps - 1].

        Returns:
            - [K, 0] if no forcing features selected
            - [K, C_f] if only spatially uniform features (doy_sincos, hour_sincos) are selected
            - [K, Lat, Lon, C_f] if spatially varying features (toa_solar) are included
        """
        if not features:
            return np.zeros((k_steps, 0), dtype=np.float32)

        has_spatial = "toa_solar" in features
        if not has_spatial:
            parts: list[np.ndarray] = []
            sl = self.forcing_vec[start_idx : start_idx + k_steps]  # [K, 4]
            if "doy_sincos" in features:
                parts.append(sl[:, 0:2])
            if "hour_sincos" in features:
                parts.append(sl[:, 2:4])
            return np.ascontiguousarray(np.concatenate(parts, axis=-1), dtype=np.float32)

        grid_parts: list[np.ndarray] = []
        sl = self.forcing_vec[start_idx : start_idx + k_steps]  # [K, 4]
        if "doy_sincos" in features:
            grid_parts.append(np.broadcast_to(sl[:, None, None, 0:2], (k_steps, self.lat_size, self.lon_size, 2)))
        if "hour_sincos" in features:
            grid_parts.append(np.broadcast_to(sl[:, None, None, 2:4], (k_steps, self.lat_size, self.lon_size, 2)))
        if "toa_solar" in features:
            grid_parts.append(self.toa_solar[start_idx : start_idx + k_steps, :, :, None])
        return np.ascontiguousarray(np.concatenate(grid_parts, axis=-1), dtype=np.float32)

    def build_full_forcing(self, features: list[str]) -> np.ndarray:
        """Build full-timeline forcing tensor matching build_forcing_seq(0, T, features)."""
        return self.build_forcing_seq(0, len(self.timestamps), features)

    def climatology_for_index(self, time_idx: int) -> np.ndarray:
        """Return [Lat, Lon, C_prog] real 1990-2019 climatology field for a dataset timestamp index."""
        h_idx = min(3, max(0, int(self.hour[time_idx]) // 6))
        d_idx = min(365, max(0, int(self.doy[time_idx]) - 1))
        return self.climatology[h_idx, d_idx]


class WeatherRolloutDataset(Dataset):
    """Returns (hist_norm[H,32,64,C], target_norm[K,32,64,C], forcing[K,...]) for K-step training."""

    def __init__(
        self,
        pack: ERA5Pack,
        split: Literal["train", "val", "test"],
        history_steps: int = 2,
        rollout_steps: int = 1,
        forcing_features: list[str] | None = None,
    ) -> None:
        self.pack = pack
        self.history_steps = history_steps
        self.rollout_steps = rollout_steps
        self.forcing_features = (
            list(forcing_features) if forcing_features is not None else ["doy_sincos", "hour_sincos"]
        )

        raw_idx = pack.train_idx if split == "train" else (pack.val_idx if split == "val" else pack.test_idx)
        idx_set = set(int(i) for i in raw_idx)
        valid: list[int] = []
        for i in raw_idx:
            t = int(i)
            if all((t - k) in idx_set for k in range(history_steps)) and all(
                (t + s) in idx_set for s in range(1, rollout_steps + 1)
            ):
                valid.append(t)
        self.indices = np.array(valid, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = int(self.indices[item])
        h = self.history_steps
        k = self.rollout_steps
        hist = self.pack.prog_norm[t - h + 1 : t + 1]  # [H, 32, 64, C]
        targets = self.pack.prog_norm[t + 1 : t + 1 + k]  # [K, 32, 64, C]
        forcings = self.pack.build_forcing_seq(t, k, self.forcing_features)
        return (
            torch.from_numpy(hist.copy()),
            torch.from_numpy(targets.copy()),
            torch.from_numpy(forcings.copy()),
        )


class DeviceRolloutBatcher:
    """Vectorized GPU-resident (with pinned-host / RAM fallback) batch gatherer for ERA5 rollouts."""

    def __init__(
        self,
        pack: ERA5Pack,
        device: torch.device,
        forcing_features: list[str] | None = None,
        vram_budget_bytes: int | None = None,
    ) -> None:
        self.pack = pack
        self.device = device
        self.forcing_features = (
            list(forcing_features) if forcing_features is not None else ["doy_sincos", "hour_sincos"]
        )

        prog_cpu = torch.from_numpy(np.ascontiguousarray(pack.prog_norm, dtype=np.float32))
        forc_cpu = torch.from_numpy(
            np.ascontiguousarray(pack.build_full_forcing(self.forcing_features), dtype=np.float32)
        )
        total_bytes = int(prog_cpu.nbytes + forc_cpu.nbytes)

        self.residency = "ram"
        store_device = torch.device("cpu")
        if device.type == "cuda":
            budget = vram_budget_bytes
            if budget is None:
                try:
                    free_vram, _total_vram = torch.cuda.mem_get_info(device)
                    budget = min(2 * 1024**3, int(free_vram * 0.35))
                except Exception:
                    budget = 512 * 1024**2
            if total_bytes <= budget:
                self.prog_t = prog_cpu.to(device)
                self.forc_t = forc_cpu.to(device)
                self.residency = "gpu-resident"
                store_device = device
            else:
                try:
                    self.prog_t = prog_cpu.pin_memory()
                    self.forc_t = forc_cpu.pin_memory()
                    self.residency = "pinned-host"
                except Exception:
                    self.prog_t = prog_cpu
                    self.forc_t = forc_cpu
                    self.residency = "ram"
        elif device.type == "mps":
            budget = vram_budget_bytes if vram_budget_bytes is not None else 1 * 1024**3
            if total_bytes <= budget:
                self.prog_t = prog_cpu.to(device)
                self.forc_t = forc_cpu.to(device)
                self.residency = "gpu-resident"
                store_device = device
            else:
                self.prog_t = prog_cpu
                self.forc_t = forc_cpu
                self.residency = "ram"
        else:
            self.prog_t = prog_cpu
            self.forc_t = forc_cpu
            self.residency = "ram"

        self.store_device = store_device
        self._valid_cache: dict[tuple[str, int, int], torch.Tensor] = {}

    def _get_valid_indices(
        self,
        split: Literal["train", "val", "test"],
        history_steps: int,
        rollout_steps: int,
    ) -> torch.Tensor:
        key = (split, history_steps, rollout_steps)
        cached = self._valid_cache.get(key)
        if cached is not None:
            return cached
        raw_idx = (
            self.pack.train_idx
            if split == "train"
            else (self.pack.val_idx if split == "val" else self.pack.test_idx)
        )
        idx_set = set(int(i) for i in raw_idx)
        valid = [
            int(i)
            for i in raw_idx
            if all((int(i) - k) in idx_set for k in range(history_steps))
            and all((int(i) + s) in idx_set for s in range(1, rollout_steps + 1))
        ]
        t_idx = torch.tensor(valid, dtype=torch.long, device=self.store_device)
        self._valid_cache[key] = t_idx
        return t_idx

    def num_samples(
        self,
        split: Literal["train", "val", "test"],
        history_steps: int,
        rollout_steps: int,
    ) -> int:
        return int(self._get_valid_indices(split, history_steps, rollout_steps).numel())

    def iter_batches(
        self,
        split: Literal["train", "val", "test"],
        history_steps: int,
        rollout_steps: int,
        batch_size: int,
        shuffle: bool = False,
        seed: int = 42,
    ):
        indices = self._get_valid_indices(split, history_steps, rollout_steps)
        n = int(indices.numel())
        if n == 0:
            return
        if shuffle:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            perm = torch.randperm(n, generator=gen, dtype=torch.long)
            if self.store_device.type != "cpu":
                perm = perm.to(self.store_device)
            order = indices.index_select(0, perm)
        else:
            order = indices

        h_off = torch.arange(-history_steps + 1, 1, dtype=torch.long, device=self.store_device)
        k_off = torch.arange(1, rollout_steps + 1, dtype=torch.long, device=self.store_device)
        f_off = torch.arange(0, rollout_steps, dtype=torch.long, device=self.store_device)
        non_blocking = self.residency == "pinned-host"
        need_transfer = self.store_device != self.device

        bs = max(1, int(batch_size))
        for start in range(0, n, bs):
            bt = order[start : start + bs]
            h_idx = bt[:, None] + h_off[None, :]
            k_idx = bt[:, None] + k_off[None, :]
            f_idx = bt[:, None] + f_off[None, :]
            hb = self.prog_t[h_idx]
            tb = self.prog_t[k_idx]
            fb = self.forc_t[f_idx]
            if need_transfer:
                hb = hb.to(self.device, non_blocking=non_blocking)
                tb = tb.to(self.device, non_blocking=non_blocking)
                fb = fb.to(self.device, non_blocking=non_blocking)
            yield hb, tb, fb
