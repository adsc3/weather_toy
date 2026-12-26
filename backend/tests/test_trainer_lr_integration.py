"""End-to-end PyTorch and FastAPI integration tests for LR scheduling and advanced train settings."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import torch

    HAS_ML = True
except ImportError:
    HAS_ML = False

from weather_toy.train.lr_schedule import (
    build_stage_spans,
    compute_batch_lr,
    resolve_lr_schedule_config,
)

PRESETS_DIR = Path(__file__).resolve().parents[1] / "weather_toy" / "presets"


def _make_synthetic_pack(work_dir: Path, pack_id: str = "synth_z500_2020_6h") -> Path:
    """Create a tiny valid 64x32 ERA5Pack on disk for real CPU PyTorch testing."""
    ds_dir = work_dir / "datasets" / pack_id
    ds_dir.mkdir(parents=True, exist_ok=True)

    n_times = 180
    lat_sz, lon_sz, n_vars = 32, 64, 1
    lats = np.linspace(87.1875, -87.1875, lat_sz, dtype=np.float32)
    lons = np.linspace(0.0, 360.0 - 5.625, lon_sz, dtype=np.float32)

    t_axis = np.arange(n_times, dtype=np.float32)[:, None, None]
    lat_rad = np.deg2rad(lats)[None, :, None]
    lon_rad = np.deg2rad(lons)[None, None, :]
    wave = (
        5500.0
        + 140.0 * np.cos(lat_rad)
        + 60.0 * np.sin(2.0 * lon_rad - 0.08 * t_axis) * np.cos(lat_rad)
        + 25.0 * np.cos(4.0 * lon_rad + 0.05 * t_axis)
    ).astype(np.float32)
    prog = wave[..., None]

    static = np.zeros((lat_sz, lon_sz, 6), dtype=np.float32)
    static[:, :, 2] = np.sin(np.deg2rad(lats))[:, None]
    static[:, :, 3] = np.cos(np.deg2rad(lats))[:, None]
    static[:, :, 4] = np.sin(np.deg2rad(lons))[None, :]
    static[:, :, 5] = np.cos(np.deg2rad(lons))[None, :]

    # Hours since 1959-01-01 starting around 2020-01-01T00Z
    timestamps = (534720 + np.arange(n_times, dtype=np.int64) * 6).astype(np.int64)
    climatology = np.broadcast_to(prog.mean(axis=0)[None, None, ...], (4, 366, lat_sz, lon_sz, n_vars)).copy()

    stats = {"mean": [5500.0], "std": [150.0], "diff_std": [0.25]}
    manifest = {
        "pack_id": pack_id,
        "mode": "real-synthetic-test",
        "resolution_key": "64x32",
        "variables": ["Z500"],
        "units": ["m"],
        "n_times": n_times,
        "config": {
            "variables": ["Z500"],
            "resolution": "64x32",
            "start_year": 2020,
            "end_year": 2020,
            "step_hours": 6,
            "history_steps": 2,
            "use_static": True,
            "use_forcing": True,
            "static_features": ["orography", "land_sea_mask", "lat_sincos", "lon_sincos"],
            "forcing_features": ["doy_sincos", "hour_sincos"],
            "train_end_year": 2020,
            "val_year": 2020,
        },
    }

    np.save(ds_dir / "prog.npy", prog)
    np.save(ds_dir / "static.npy", static)
    np.save(ds_dir / "timestamps.npy", timestamps)
    np.save(ds_dir / "climatology.npy", climatology)
    np.save(ds_dir / "latitudes.npy", lats)
    np.save(ds_dir / "longitudes.npy", lons)
    (ds_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return ds_dir


def _parse_sse_events(body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in body.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


@unittest.skipUnless(HAS_ML, "PyTorch and NumPy are required for trainer integration tests")
class TestTrainerLRIntegration(unittest.TestCase):
    def setUp(self) -> None:
        from weather_toy.graph.schema import DatasetConfig, ModelIR

        self._tmp = tempfile.TemporaryDirectory()
        self.work_dir = Path(self._tmp.name)
        self.pack_id = "synth_z500_2020_6h"
        _make_synthetic_pack(self.work_dir, self.pack_id)

        raw_ir = json.loads((PRESETS_DIR / "tiny_unet.json").read_text(encoding="utf-8"))
        self.ir = ModelIR.model_validate(raw_ir)
        self.ds_cfg = DatasetConfig(
            variables=["Z500"],
            resolution="64x32",
            start_year=2020,
            end_year=2020,
            step_hours=6,
            history_steps=2,
            use_static=True,
            use_forcing=True,
            train_end_year=2020,
            val_year=2020,
        )
        self._prev_work_dir = os.environ.get("WEATHER_TOY_WORK_DIR")
        os.environ["WEATHER_TOY_WORK_DIR"] = str(self.work_dir)

    def tearDown(self) -> None:
        if self._prev_work_dir is None:
            os.environ.pop("WEATHER_TOY_WORK_DIR", None)
        else:
            os.environ["WEATHER_TOY_WORK_DIR"] = self._prev_work_dir
        self._tmp.cleanup()

    def _run_job(self, run_id: str, train_cfg: dict[str, Any]) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
        from weather_toy.train.trainer import RealTrainingJob

        job = RealTrainingJob(
            run_id=run_id,
            work_dir=self.work_dir,
            pack_id=self.pack_id,
            ir=self.ir,
            dataset_cfg=self.ds_cfg,
            train_cfg=train_cfg,
        )
        job._run()
        events, _, done = job.get_events_since(0)
        self.assertTrue(done)
        errors = [e for e in events if e.get("type") == "error"]
        self.assertEqual(errors, [], f"Training job emitted errors: {errors}")
        meta_path = self.work_dir / "runs" / run_id / "meta.json"
        self.assertTrue(meta_path.exists())
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return job, events, meta

    def test_real_training_default_cosine_and_meta(self) -> None:
        train_cfg = {
            "learning_rate": 1e-3,
            "batch_size": 16,
            "device": "cpu",
            "max_batches_per_epoch": 4,
            "eval_inits": 4,
            "rollout_curriculum": True,
            "rollout_schedule": [
                {"steps": 1, "epochs": 2},
                {"steps": 2, "epochs": 2},
            ],
            "loss_type": "mse",
        }
        job, events, meta = self._run_job("run_default_cos", train_cfg)
        self.assertTrue(any(e.get("type") == "done" for e in events))

        lh = meta["loss_history"]
        self.assertEqual(len(lh), 4)
        for item in lh:
            self.assertIsNotNone(item["lr"])
            self.assertIsNotNone(item["lr_start"])
            self.assertGreater(item["lr_start"], item["lr"])

        # Monotonically decreasing across epochs under default global cosine
        for i in range(1, len(lh)):
            self.assertLess(lh[i]["lr_start"], lh[i - 1]["lr"])

        # Exact match with lr_schedule formula (n_batches_ep = 4 due to max_batches_per_epoch)
        spans = build_stage_spans(train_cfg["rollout_schedule"])
        cfg = resolve_lr_schedule_config(None)
        expected_ep1_start = compute_batch_lr(1e-3, cfg, spans, 1, 0, 4)
        expected_ep4_end = compute_batch_lr(1e-3, cfg, spans, 4, 3, 4)
        self.assertAlmostEqual(lh[0]["lr_start"], expected_ep1_start, places=7)
        self.assertAlmostEqual(lh[3]["lr"], expected_ep4_end, places=7)

        snap = job.snapshot()
        self.assertEqual(snap["current_lr"], lh[-1]["lr"])
        self.assertEqual(meta["lr_summary"], "Cosine (1→0.05×)")
        self.assertEqual(meta["train_config"]["lr_schedule"]["type"], "cosine")
        self.assertAlmostEqual(meta["train_config"]["weight_decay"], 1e-4)
        self.assertAlmostEqual(meta["train_config"]["grad_clip"], 1.0)
        run_dir = self.work_dir / "runs" / "run_default_cos"
        self.assertTrue((run_dir / "model.pt").exists())
        ver_path = run_dir / "verification.json"
        self.assertTrue(ver_path.exists())

        ver = json.loads(ver_path.read_text(encoding="utf-8"))
        lead_hours = ver["lead_hours"]
        z500 = ver["per_variable"]["Z500"]
        expected_regions = {"nh_extratropics", "tropics", "sh_extratropics", "east_asia"}
        self.assertIn("by_region", z500)
        self.assertEqual(set(z500["by_region"].keys()), expected_regions)

        ref_lh = 72 if 72 in lead_hours else ver["headline_hours"][-1]
        ref_idx = lead_hours.index(ref_lh)
        by_lead_regions = {
            row["region"]: row for row in z500["by_lead"][str(ref_lh)]["regions"]
        }
        for rkey in expected_regions:
            reg = z500["by_region"][rkey]
            self.assertEqual(len(reg["model_rmse"]), len(lead_hours))
            self.assertEqual(len(reg["model_acc"]), len(lead_hours))
            self.assertEqual(len(reg["activity_ratio"]), len(lead_hours))
            for field in ("model_rmse", "model_acc", "activity_ratio"):
                self.assertTrue(all(math.isfinite(v) for v in reg[field]))
            self.assertEqual(reg["model_rmse"][ref_idx], by_lead_regions[rkey]["rmse"])

        # Confirm quick check path omits regional curves while preserving global/by_lead data
        from weather_toy.data.dataset import ERA5Pack
        from weather_toy.eval.verification import run_verification
        from weather_toy.graph.compiler import compile_model

        pack = ERA5Pack(self.work_dir / "datasets" / self.pack_id)
        model = compile_model(self.ir, self.ds_cfg, stats=pack.stats)
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
        quick_ver = run_verification(
            model, pack, torch.device("cpu"), max_lead_hours=max(lead_hours), max_inits=4, include_regional_curves=False
        )
        self.assertNotIn("by_region", quick_ver["per_variable"]["Z500"])
        self.assertIn("by_lead", quick_ver["per_variable"]["Z500"])

    def test_real_training_per_stage_cosine_warmup_stage_scales_and_optimizer_opts(self) -> None:
        train_cfg = {
            "learning_rate": 1e-3,
            "lr_schedule": {
                "type": "cosine",
                "min_lr_ratio": 0.1,
                "warmup_epochs": 0.5,
                "stage_decay_mode": "per_stage",
                "use_stage_lr_scales": True,
            },
            "weight_decay": 0.0,
            "grad_clip": 0.0,
            "seed": 123,
            "batch_size": 16,
            "device": "cpu",
            "max_batches_per_epoch": 4,
            "eval_inits": 4,
            "rollout_curriculum": True,
            "rollout_schedule": [
                {"steps": 1, "epochs": 2, "lr_scale": 1.0},
                {"steps": 2, "epochs": 2, "lr_scale": 0.3},
            ],
            "loss_type": "mse",
        }
        _, _, meta = self._run_job("run_per_stage", train_cfg)
        lh = meta["loss_history"]
        self.assertEqual(len(lh), 4)
        # Epoch 1 batch 0: warmup = (1/4)/0.5 = 0.5 -> 5e-4
        self.assertAlmostEqual(lh[0]["lr_start"], 5e-4, places=7)
        # Epoch 3 restarts cleanly at 1e-3 * 0.3 = 3e-4 (no warmup in stage 2)
        self.assertAlmostEqual(lh[2]["lr_start"], 3e-4, places=7)
        # Epoch 4 decays below 3e-4
        self.assertLess(lh[3]["lr"], 3e-4)

        tc_saved = meta["train_config"]
        self.assertEqual(tc_saved["weight_decay"], 0.0)
        self.assertEqual(tc_saved["grad_clip"], 0.0)
        self.assertEqual(tc_saved["seed"], 123)
        self.assertAlmostEqual(tc_saved["rollout_schedule"][1]["lr_scale"], 0.3)
        self.assertEqual(
            meta["lr_summary"],
            "Cosine (stage, w=0.5ep, 1→0.1×) · StageLR[1×→0.3×]",
        )

    def test_real_training_constant_with_stage_scales(self) -> None:
        train_cfg = {
            "learning_rate": 1e-3,
            "lr_schedule": {
                "type": "constant",
                "warmup_epochs": 0.0,
                "use_stage_lr_scales": True,
            },
            "batch_size": 16,
            "device": "cpu",
            "max_batches_per_epoch": 4,
            "eval_inits": 4,
            "rollout_curriculum": True,
            "rollout_schedule": [
                {"steps": 1, "epochs": 2, "lr_scale": 1.0},
                {"steps": 2, "epochs": 2, "lr_scale": 0.5},
            ],
            "loss_type": "mse",
        }
        _, _, meta = self._run_job("run_const_stages", train_cfg)
        lh = meta["loss_history"]
        self.assertEqual(len(lh), 4)
        self.assertAlmostEqual(lh[0]["lr_start"], 1e-3, places=7)
        self.assertAlmostEqual(lh[0]["lr"], 1e-3, places=7)
        self.assertAlmostEqual(lh[1]["lr_start"], 1e-3, places=7)
        self.assertAlmostEqual(lh[1]["lr"], 1e-3, places=7)
        self.assertAlmostEqual(lh[2]["lr_start"], 5e-4, places=7)
        self.assertAlmostEqual(lh[2]["lr"], 5e-4, places=7)
        self.assertAlmostEqual(lh[3]["lr_start"], 5e-4, places=7)
        self.assertAlmostEqual(lh[3]["lr"], 5e-4, places=7)
        self.assertEqual(meta["lr_summary"], "固定 · StageLR[1×→0.5×]")

    def test_real_training_plateau_mode(self) -> None:
        train_cfg = {
            "learning_rate": 1e-3,
            "lr_schedule": {
                "type": "plateau",
                "plateau_factor": 0.5,
                "plateau_patience": 1,
                "min_lr_ratio": 0.1,
                "warmup_epochs": 0.0,
            },
            "batch_size": 16,
            "device": "cpu",
            "max_batches_per_epoch": 4,
            "eval_inits": 4,
            "rollout_curriculum": False,
            "epochs": 4,
            "loss_type": "mse",
        }
        _, _, meta = self._run_job("run_plateau", train_cfg)
        lh = meta["loss_history"]
        self.assertEqual(len(lh), 4)
        for item in lh:
            self.assertIsNotNone(item["lr"])
            self.assertIsNotNone(item["lr_start"])
            self.assertGreaterEqual(item["lr"], 1e-4 - 1e-10)
            self.assertLessEqual(item["lr_start"], 1e-3 + 1e-10)
        self.assertEqual(meta["lr_summary"], "Plateau (×0.5, p=1, min=0.1×)")

    def test_seed_reproducibility(self) -> None:
        cfg = {
            "learning_rate": 1e-3,
            "batch_size": 16,
            "device": "cpu",
            "max_batches_per_epoch": 4,
            "eval_inits": 4,
            "rollout_curriculum": False,
            "epochs": 1,
            "seed": 777,
            "loss_type": "mse",
        }
        _, _, m1 = self._run_job("run_seed_a", cfg)
        _, _, m2 = self._run_job("run_seed_b", cfg)
        self.assertAlmostEqual(
            m1["loss_history"][0]["train_loss"],
            m2["loss_history"][0]["train_loss"],
            places=6,
        )

    def test_fastapi_real_and_sim_endpoints_and_legacy_meta(self) -> None:
        from fastapi.testclient import TestClient
        from weather_toy import server

        server._RUNS.clear()
        client = TestClient(server.create_app())
        try:
            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            self.assertTrue(health.json()["torch_available"])

            # Sim endpoint with custom lr_schedule and stage lr_scale
            sim_res = client.post(
                "/api/train/start",
                json={
                    "ir": self.ir.model_dump(),
                    "dataset": self.ds_cfg.model_dump(),
                    "mode": "sim",
                    "train": {
                        "epochs": 4,
                        "batch_size": 16,
                        "learning_rate": 1e-3,
                        "lr_schedule": {
                            "type": "cosine",
                            "min_lr_ratio": 0.1,
                            "warmup_epochs": 0.5,
                            "stage_decay_mode": "per_stage",
                            "use_stage_lr_scales": True,
                        },
                        "weight_decay": 5e-4,
                        "grad_clip": 0.5,
                        "rollout_curriculum": True,
                        "rollout_schedule": [
                            {"steps": 1, "epochs": 2, "lr_scale": 1.0},
                            {"steps": 2, "epochs": 2, "lr_scale": 0.4},
                        ],
                    },
                },
            )
            self.assertEqual(sim_res.status_code, 200, sim_res.text)
            sim_id = sim_res.json()["run_id"]
            sim_stream = client.get(f"/api/train/stream/{sim_id}")
            self.assertEqual(sim_stream.status_code, 200)
            sim_epochs = [e for e in _parse_sse_events(sim_stream.text) if e.get("type") == "epoch"]
            self.assertEqual(len(sim_epochs), 4)
            self.assertIn("lr", sim_epochs[0])
            self.assertIn("lr_start", sim_epochs[0])
            self.assertIn("rollout_steps", sim_epochs[0])
            self.assertAlmostEqual(sim_epochs[2]["lr_start"], 4e-4, places=7)

            # Real endpoint via FastAPI + SSE + Verification GET
            real_res = client.post(
                "/api/train/start",
                json={
                    "ir": self.ir.model_dump(),
                    "dataset": self.ds_cfg.model_dump(),
                    "pack_id": self.pack_id,
                    "mode": "real",
                    "train": {
                        "epochs": 2,
                        "batch_size": 16,
                        "learning_rate": 5e-4,
                        "weight_decay": 2e-4,
                        "grad_clip": 0.8,
                        "max_batches_per_epoch": 3,
                        "eval_inits": 4,
                        "device": "cpu",
                        "rollout_curriculum": True,
                        "rollout_schedule": [
                            {"steps": 1, "epochs": 1, "lr_scale": 1.0},
                            {"steps": 2, "epochs": 1, "lr_scale": 0.5},
                        ],
                        "lr_schedule": {
                            "type": "cosine",
                            "min_lr_ratio": 0.05,
                            "warmup_epochs": 0.0,
                            "stage_decay_mode": "global",
                            "use_stage_lr_scales": True,
                        },
                    },
                },
            )
            self.assertEqual(real_res.status_code, 200, real_res.text)
            real_id = real_res.json()["run_id"]
            real_stream = client.get(f"/api/train/stream/{real_id}")
            self.assertEqual(real_stream.status_code, 200)
            real_events = _parse_sse_events(real_stream.text)
            self.assertTrue(any(e.get("type") == "done" for e in real_events), f"Events: {real_events}")
            progress_events = [e for e in real_events if e.get("type") == "progress"]
            self.assertTrue(
                any(e.get("phase") == "train" and int(e.get("batch", 0)) >= 1 for e in progress_events),
                f"Expected train batch progress events, got: {progress_events}",
            )
            self.assertTrue(
                any(e.get("phase") == "val" for e in progress_events),
                f"Expected val phase progress event, got: {progress_events}",
            )

            runs_list = client.get("/api/verify/runs")
            self.assertEqual(runs_list.status_code, 200)
            self.assertTrue(any(r["run_id"] == real_id for r in runs_list.json()))

            detail = client.get(f"/api/verify/runs/{real_id}")
            self.assertEqual(detail.status_code, 200)
            meta = detail.json()["meta"]
            self.assertEqual(meta["lr_summary"], "Cosine (1→0.05×) · StageLR[1×→0.5×]")
            self.assertEqual(meta["train_config"]["lr_schedule"]["use_stage_lr_scales"], True)
            self.assertAlmostEqual(meta["train_config"]["weight_decay"], 2e-4)
            self.assertAlmostEqual(meta["train_config"]["grad_clip"], 0.8)
            self.assertIsNotNone(meta["loss_history"][0]["lr"])

            # Legacy meta.json backfill check
            legacy_dir = self.work_dir / "runs" / "legacy_run"
            legacy_dir.mkdir(parents=True, exist_ok=True)
            legacy_meta = {
                "run_id": "legacy_run",
                "mode": "real-pytorch",
                "pack_id": self.pack_id,
                "model_name": self.ir.name,
                "device": "cpu",
                "total_params": 1000,
                "ln_style": "pre",
                "head_mode": "residual_diff_norm",
                "pad_modes": ["spherical"],
                "variables": ["Z500"],
                "train_config": {
                    "epochs": 8,
                    "batch_size": 16,
                    "learning_rate": 3e-4,
                    "loss_type": "mse",
                    "rollout_curriculum": True,
                    "seed": 42,
                },
                "duration_sec": 1.0,
                "created_at": "2026-01-01T00:00:00Z",
                "headline": {
                    "variable": "Z500",
                    "unit": "m",
                    "rmse_72h": 50.0,
                    "persistence_rmse_72h": 80.0,
                    "acc_72h": 0.75,
                    "acc_06_hours": 96.0,
                    "activity_72h": 0.9,
                },
            }
            (legacy_dir / "meta.json").write_text(json.dumps(legacy_meta), encoding="utf-8")
            (legacy_dir / "verification.json").write_text("{}", encoding="utf-8")
            leg_res = client.get("/api/verify/runs/legacy_run")
            self.assertEqual(leg_res.status_code, 200)
            self.assertEqual(leg_res.json()["meta"]["lr_summary"], "Cosine (1→0.05×)")
        finally:
            server._RUNS.clear()


if __name__ == "__main__":
    unittest.main()
