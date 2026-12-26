"""Real PyTorch training loop with Rollout curriculum, checkpoint persistence, and SSE events."""

from __future__ import annotations

from contextlib import nullcontext
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ..data.dataset import DeviceRolloutBatcher, ERA5Pack
from ..eval.verification import run_verification
from ..graph.compiler import compile_model
from ..graph.schema import DatasetConfig, ModelIR
from .losses import WeatherLoss, resolve_loss_config, summarize_loss_config
from .lr_schedule import (
    PlateauLRState,
    build_stage_spans,
    compute_batch_lr,
    resolve_lr_schedule_config,
    resolve_rollout_schedule_with_stages,
    summarize_lr_schedule,
)


def pick_device(requested: str = "auto") -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _configure_device_runtime(device: torch.device) -> tuple[bool, torch.dtype, str, str | None]:
    """Configure TF32/cuDNN/AMP precision for the selected device."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        gpu_name = None
        try:
            gpu_name = torch.cuda.get_device_name(device)
        except Exception:
            gpu_name = "CUDA GPU"
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, "bf16", gpu_name
        return True, torch.float16, "fp16", gpu_name
    return False, torch.float32, "fp32", None


def _effective_batch_size(
    batch_size: int, k_roll: int, device: torch.device, lat_size: int = 32
) -> int:
    """Keep larger batches on GPU during multi-step rollouts instead of dividing by k_roll."""
    if lat_size > 64:
        if device.type in ("cuda", "mps"):
            return batch_size if k_roll <= 1 else max(4, min(batch_size, 32 if k_roll <= 2 else 16))
        return max(4, min(batch_size, 8 if k_roll <= 2 else 4))
    if device.type in ("cuda", "mps"):
        return batch_size if k_roll <= 4 else max(16, batch_size // 2)
    return batch_size if k_roll <= 2 else max(8, batch_size // 2)


def resolve_rollout_schedule(train_cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[int]]:
    """Resolve explicit rollout_schedule or legacy rollout_curriculum into (stages, per_epoch_k_list)."""
    return resolve_rollout_schedule_with_stages(train_cfg)


def _is_cuda_oom(exc: BaseException) -> bool:
    oom_types: list[type[BaseException]] = []
    if hasattr(torch, "cuda") and hasattr(torch.cuda, "OutOfMemoryError"):
        oom_types.append(torch.cuda.OutOfMemoryError)
    if hasattr(torch, "OutOfMemoryError"):
        oom_types.append(torch.OutOfMemoryError)
    if oom_types and isinstance(exc, tuple(oom_types)):
        return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    return False


def _format_oom_error(exc: BaseException, eff_bs: int, stage_label: str) -> str:
    short = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    return (
        f"GPU メモリ (VRAM) 不足により学習を停止しました（{stage_label}・batch_size={eff_bs} でも OOM）。"
        "batch_size を下げるか、GridDownsample / PatchEmbed でトークン数を削減、"
        f"または Attention の heads・層数を減らして再実行してください。（{short}）"
    )


class RealTrainingJob:
    """Runs real PyTorch training on a background thread with replayable SSE event log."""

    def __init__(
        self,
        run_id: str,
        work_dir: Path,
        pack_id: str,
        ir: ModelIR,
        dataset_cfg: DatasetConfig,
        train_cfg: dict[str, Any],
    ) -> None:
        self.run_id = run_id
        self.work_dir = work_dir
        self.pack_id = pack_id
        self.ir = ir
        self.dataset_cfg = dataset_cfg
        self.train_cfg = train_cfg
        self.stop_event = threading.Event()
        self.done = False
        self._lock = threading.Lock()
        self._event_log: list[dict[str, Any]] = []
        self.rollout_stages, self.epoch_plan = resolve_rollout_schedule(self.train_cfg)
        self.total_epochs = len(self.epoch_plan)
        self.current_epoch = 0
        self.current_batch = 0
        self.total_batches = 0
        self.phase = "init"
        self.stage = "モデル初期化中..."
        self.device_str = ""
        self.gpu_name: str | None = None
        self.amp_mode = ""
        self.data_residency = ""
        self.latest_perf: dict[str, Any] | None = None
        self.status_message = ""
        self.status_level = "info"
        self.oom_notice = ""
        self.stop_requested = False
        self.latest_lr: float | None = None
        self.latest_batch_loss: float | None = None
        self.loss_history: list[dict[str, Any]] = []
        self.latest_metrics: dict[str, Any] | None = None
        self.started_at = time.time()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        with self._lock:
            self.stop_requested = True
        self._emit(
            {
                "type": "status",
                "level": "warn",
                "message": "停止要求を受け付けました（現在のバッチ完了後に停止処理へ移行します）...",
            }
        )

    def _emit(self, payload: dict[str, Any]) -> None:
        with self._lock:
            ev_type = payload.get("type")
            if ev_type == "start":
                self.device_str = str(payload.get("device", self.device_str))
                self.total_epochs = int(payload.get("total_epochs", self.total_epochs))
                if payload.get("gpu_name"):
                    self.gpu_name = str(payload["gpu_name"])
                if payload.get("amp_mode"):
                    self.amp_mode = str(payload["amp_mode"])
                if payload.get("data_residency"):
                    self.data_residency = str(payload["data_residency"])
                self.phase = "init"
                self.stage = f"モデル初期化 ({self.device_str or 'cpu'})"
            elif ev_type == "progress":
                if payload.get("epoch") is not None:
                    self.current_epoch = int(payload["epoch"])
                if payload.get("total_epochs") is not None:
                    self.total_epochs = int(payload["total_epochs"])
                if payload.get("batch") is not None:
                    self.current_batch = int(payload["batch"])
                if payload.get("total_batches") is not None:
                    self.total_batches = int(payload["total_batches"])
                if payload.get("phase"):
                    self.phase = str(payload["phase"])
                if payload.get("stage"):
                    self.stage = str(payload["stage"])
                if payload.get("lr") is not None:
                    self.latest_lr = float(payload["lr"])
                if payload.get("batch_loss") is not None:
                    self.latest_batch_loss = float(payload["batch_loss"])
                if payload.get("effective_batch_size") is not None or payload.get("samples_per_sec") is not None:
                    prev_perf = dict(self.latest_perf or {})
                    prev_perf.setdefault("data_residency", self.data_residency)
                    prev_perf.setdefault("amp_mode", self.amp_mode)
                    prev_perf.setdefault("gpu_name", self.gpu_name)
                    if payload.get("effective_batch_size") is not None:
                        prev_perf["effective_batch_size"] = payload["effective_batch_size"]
                    if payload.get("samples_per_sec") is not None:
                        prev_perf["samples_per_sec"] = payload["samples_per_sec"]
                    self.latest_perf = prev_perf
            elif ev_type == "epoch":
                self.current_epoch = int(payload.get("epoch", self.current_epoch))
                self.total_epochs = int(payload.get("total_epochs", self.total_epochs))
                self.current_batch = 0
                self.total_batches = 0
                self.phase = "epoch_done"
                if payload.get("stage"):
                    self.stage = str(payload["stage"])
                if payload.get("metrics"):
                    self.latest_metrics = payload["metrics"]
                if payload.get("lr") is not None:
                    self.latest_lr = float(payload["lr"])
                if "epoch_sec" in payload or "samples_per_sec" in payload:
                    self.latest_perf = {
                        "data_residency": self.data_residency,
                        "amp_mode": self.amp_mode,
                        "gpu_name": self.gpu_name,
                        "effective_batch_size": payload.get("effective_batch_size"),
                        "epoch_sec": payload.get("epoch_sec"),
                        "samples_per_sec": payload.get("samples_per_sec"),
                    }
                self.loss_history.append(
                    {
                        "epoch": self.current_epoch,
                        "rollout_steps": int(payload.get("rollout_steps", 1)),
                        "train_loss": payload.get("train_loss", 0.0),
                        "val_loss": payload.get("val_loss", 0.0),
                        "train_loss_1step": payload.get("train_loss_1step", payload.get("train_loss", 0.0)),
                        "val_loss_1step": payload.get("val_loss_1step", payload.get("val_loss", 0.0)),
                        "stage": self.stage,
                        "lr": payload.get("lr"),
                        "lr_start": payload.get("lr_start"),
                        "rmse_72h": payload.get("rmse_72h", 0.0),
                        "acc_72h": payload.get("acc_72h", 0.0),
                        "epoch_sec": payload.get("epoch_sec"),
                        "samples_per_sec": payload.get("samples_per_sec"),
                    }
                )
            elif ev_type == "status" and payload.get("message"):
                self.status_message = str(payload["message"])
                self.status_level = str(payload.get("level", "info"))
                if payload.get("oom_notice"):
                    self.oom_notice = str(payload["oom_notice"])
                if payload.get("effective_batch_size") is not None:
                    prev_perf = dict(self.latest_perf or {})
                    prev_perf["effective_batch_size"] = payload["effective_batch_size"]
                    self.latest_perf = prev_perf
            elif ev_type == "done":
                self.phase = "done"
                self.status_level = "info"
                if payload.get("metrics"):
                    self.latest_metrics = payload["metrics"]
                self.status_message = f"実学習・フル検証完了 ({payload.get('duration_sec', '')}s)"
            elif ev_type == "error" and payload.get("message"):
                self.phase = "error"
                self.stage = "エラー停止"
                self.status_level = "error"
                self.status_message = f"エラー: {payload['message']}"
            self._event_log.append(payload)

    def get_events_since(self, cursor: int) -> tuple[list[dict[str, Any]], int, bool]:
        with self._lock:
            start = max(0, min(cursor, len(self._event_log)))
            batch = list(self._event_log[start:])
            return batch, len(self._event_log), self.done

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "run_id": self.run_id,
                "mode": "real-pytorch",
                "pack_id": self.pack_id,
                "model_name": self.ir.name,
                "device": self.device_str,
                "gpu_name": self.gpu_name,
                "amp_mode": self.amp_mode,
                "data_residency": self.data_residency,
                "effective_batch_size": (self.latest_perf or {}).get("effective_batch_size"),
                "epoch_sec": (self.latest_perf or {}).get("epoch_sec"),
                "samples_per_sec": (self.latest_perf or {}).get("samples_per_sec"),
                "current_lr": self.latest_lr,
                "epoch": self.current_epoch,
                "total_epochs": self.total_epochs,
                "batch": self.current_batch,
                "total_batches": self.total_batches,
                "phase": self.phase,
                "batch_loss": self.latest_batch_loss,
                "stage": self.stage,
                "status_message": self.status_message,
                "status_level": self.status_level,
                "oom_notice": self.oom_notice,
                "stop_requested": self.stop_requested,
                "done": self.done,
                "loss_history": list(self.loss_history),
                "metrics": self.latest_metrics,
                "event_cursor": len(self._event_log),
            }

    def _run(self) -> None:
        t0 = time.time()
        try:
            seed_base = int(self.train_cfg.get("seed", 42))
            torch.manual_seed(seed_base)
            np.random.seed(seed_base)

            pack = ERA5Pack(self.work_dir / "datasets" / self.pack_id)
            eff_cfg = self.dataset_cfg.model_copy(
                update={
                    "variables": pack.variables,
                    "step_hours": pack.step_hours,
                    "resolution": pack.resolution,
                    "static_features": self.dataset_cfg.resolved_static_features(),
                    "forcing_features": self.dataset_cfg.resolved_forcing_features(),
                    "use_static": len(self.dataset_cfg.resolved_static_features()) > 0,
                    "use_forcing": len(self.dataset_cfg.resolved_forcing_features()) > 0,
                }
            )
            device = pick_device(str(self.train_cfg.get("device", "auto")))
            use_amp, amp_dtype, amp_mode, gpu_name = _configure_device_runtime(device)

            model = compile_model(self.ir, eff_cfg, stats=pack.stats).to(device)
            total_params = sum(p.numel() for p in model.parameters())

            epochs = len(self.epoch_plan)
            batch_size = max(4, min(256, int(self.train_cfg.get("batch_size", 32))))
            lr = max(1e-8, float(self.train_cfg.get("learning_rate", 3e-4)))
            lr_cfg = resolve_lr_schedule_config(self.train_cfg.get("lr_schedule"))
            weight_decay = max(0.0, float(self.train_cfg.get("weight_decay", 1e-4)))
            grad_clip = max(0.0, float(self.train_cfg.get("grad_clip", 1.0)))
            loss_type = str(self.train_cfg.get("loss_type", "mse"))
            loss_cfg = resolve_loss_config(self.train_cfg.get("loss_config"), loss_type)
            max_batches_per_epoch = int(self.train_cfg.get("max_batches_per_epoch", 0))

            criterion = WeatherLoss(
                pack.latitudes,
                loss_type=loss_type,
                loss_config=loss_cfg,
                variables=pack.variables,
                longitudes_deg=pack.longitudes,
            ).to(device)

            if device.type == "cuda":
                try:
                    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=True)
                except (TypeError, RuntimeError):
                    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            else:
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

            stage_spans = build_stage_spans(self.rollout_stages)
            plateau_state = PlateauLRState(
                factor=lr_cfg.plateau_factor,
                patience=lr_cfg.plateau_patience,
                min_ratio=lr_cfg.min_lr_ratio,
            )
            # Only use GradScaler for fp16; bf16 does not need loss scaling or extra sync checks
            scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

            static_t = torch.from_numpy(pack.select_static(model.static_features)).to(device)
            h_steps = eff_cfg.history_steps
            batcher = DeviceRolloutBatcher(pack, device, forcing_features=model.forcing_features)
            oom_bs_override: dict[int, int] = {}

            self._emit(
                {
                    "type": "start",
                    "mode": "real-pytorch",
                    "run_id": self.run_id,
                    "device": str(device),
                    "gpu_name": gpu_name,
                    "amp_mode": amp_mode,
                    "data_residency": batcher.residency,
                    "total_epochs": epochs,
                    "total_params": total_params,
                    "pack_id": self.pack_id,
                }
            )

            loss_history: list[dict[str, Any]] = []
            ep_secs: list[float] = []
            ep_sps: list[float] = []
            total_completed_batches = 0

            for ep, k_roll in enumerate(self.epoch_plan, start=1):
                if self.stop_event.is_set():
                    break
                prog = ep / epochs
                stage_label = f"{k_roll}-step ({k_roll * pack.step_hours}h)"
                eff_bs = oom_bs_override.get(
                    k_roll, _effective_batch_size(batch_size, k_roll, device, lat_size=pack.lat_size)
                )
                stopped_mid_epoch = False

                while True:
                    if self.stop_event.is_set():
                        stopped_mid_epoch = True
                        break
                    ep_t0 = time.perf_counter()
                    last_progress_t = ep_t0
                    n_samples_ep = batcher.num_samples("train", h_steps, k_roll)
                    raw_batches_ep = max(1, math.ceil(n_samples_ep / max(1, eff_bs)))
                    n_batches_ep = (
                        min(raw_batches_ep, max_batches_per_epoch)
                        if max_batches_per_epoch > 0
                        else raw_batches_ep
                    )
                    ep_lr_start: float | None = None
                    ep_lr_end: float = lr

                    tr_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
                    tr_1step_sum = torch.zeros((), device=device, dtype=torch.float32)
                    n_tr_batches = 0
                    n_tr_samples = 0

                    val_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
                    val_1step_sum = torch.zeros((), device=device, dtype=torch.float32)
                    n_va_batches = 0

                    self._emit(
                        {
                            "type": "progress",
                            "mode": "real-pytorch",
                            "epoch": ep,
                            "total_epochs": epochs,
                            "batch": 0,
                            "total_batches": n_batches_ep,
                            "phase": "train",
                            "rollout_steps": k_roll,
                            "stage": stage_label,
                            "effective_batch_size": eff_bs,
                            "progress": round((ep - 1) / max(1, epochs), 4),
                            "elapsed_sec": 0.0,
                        }
                    )

                    try:
                        model.train()
                        for bi, (hb, tb, fb) in enumerate(
                            batcher.iter_batches(
                                "train",
                                h_steps,
                                k_roll,
                                eff_bs,
                                shuffle=True,
                                seed=seed_base + ep * 1009,
                            )
                        ):
                            if self.stop_event.is_set():
                                stopped_mid_epoch = True
                                break
                            if max_batches_per_epoch > 0 and bi >= max_batches_per_epoch:
                                break
                            batch_lr = compute_batch_lr(
                                lr,
                                lr_cfg,
                                stage_spans,
                                ep,
                                bi,
                                n_batches_ep,
                                plateau_mult=plateau_state.multiplier,
                            )
                            for pg in optimizer.param_groups:
                                pg["lr"] = batch_lr
                            if ep_lr_start is None:
                                ep_lr_start = batch_lr
                            ep_lr_end = batch_lr

                            optimizer.zero_grad(set_to_none=True)
                            amp_ctx = (
                                torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True)
                                if use_amp
                                else nullcontext()
                            )
                            with amp_ctx:
                                pred = model.rollout(hb, static_t, fb)
                                loss = criterion(pred, tb)
                            if scaler.is_enabled():
                                scaler.scale(loss).backward()
                                if grad_clip > 0.0:
                                    scaler.unscale_(optimizer)
                                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                                scaler.step(optimizer)
                                scaler.update()
                            else:
                                loss.backward()
                                if grad_clip > 0.0:
                                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                                optimizer.step()

                            l_det = loss.detach().float()
                            tr_loss_sum += l_det
                            if k_roll == 1:
                                tr_1step_sum += l_det
                            else:
                                with torch.no_grad():
                                    tr_1step_sum += criterion(
                                        pred.detach()[:, :1].float(), tb[:, :1].float()
                                    ).detach().float()
                            n_tr_batches += 1
                            n_tr_samples += int(hb.shape[0])
                            total_completed_batches += 1

                            now_t = time.perf_counter()
                            if n_tr_batches == 1 or n_tr_batches >= n_batches_ep or (now_t - last_progress_t) >= 0.75:
                                last_progress_t = now_t
                                elapsed_ep = max(1e-3, now_t - ep_t0)
                                running_loss = round(float(tr_loss_sum.item()) / max(1, n_tr_batches), 5)
                                frac = min(1.0, n_tr_batches / max(1, n_batches_ep))
                                self._emit(
                                    {
                                        "type": "progress",
                                        "mode": "real-pytorch",
                                        "epoch": ep,
                                        "total_epochs": epochs,
                                        "batch": n_tr_batches,
                                        "total_batches": n_batches_ep,
                                        "phase": "train",
                                        "rollout_steps": k_roll,
                                        "stage": stage_label,
                                        "effective_batch_size": eff_bs,
                                        "batch_loss": running_loss,
                                        "lr": float(f"{batch_lr:.6g}"),
                                        "elapsed_sec": round(elapsed_ep, 1),
                                        "samples_per_sec": round(n_tr_samples / elapsed_ep, 1),
                                        "progress": round(((ep - 1) + frac * 0.9) / max(1, epochs), 4),
                                    }
                                )

                        if stopped_mid_epoch or self.stop_event.is_set():
                            stopped_mid_epoch = True
                            break

                        # Validation pass (matched k_roll + parallel 1-step)
                        self._emit(
                            {
                                "type": "progress",
                                "mode": "real-pytorch",
                                "epoch": ep,
                                "total_epochs": epochs,
                                "batch": n_tr_batches,
                                "total_batches": n_batches_ep,
                                "phase": "val",
                                "rollout_steps": k_roll,
                                "stage": stage_label,
                                "effective_batch_size": eff_bs,
                                "elapsed_sec": round(time.perf_counter() - ep_t0, 1),
                                "progress": round(((ep - 1) + 0.92) / max(1, epochs), 4),
                            }
                        )
                        model.eval()
                        val_amp_ctx = (
                            torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True)
                            if use_amp
                            else nullcontext()
                        )
                        with torch.no_grad(), val_amp_ctx:
                            val_cap = max(4, max_batches_per_epoch // 3) if max_batches_per_epoch > 0 else 0
                            for bi, (hb, tb, fb) in enumerate(
                                batcher.iter_batches("val", h_steps, k_roll, eff_bs, shuffle=False)
                            ):
                                if self.stop_event.is_set():
                                    stopped_mid_epoch = True
                                    break
                                if val_cap > 0 and bi >= val_cap:
                                    break
                                pred = model.rollout(hb, static_t, fb)
                                vl_det = criterion(pred, tb).detach().float()
                                val_loss_sum += vl_det
                                if k_roll == 1:
                                    val_1step_sum += vl_det
                                else:
                                    val_1step_sum += criterion(pred[:, :1], tb[:, :1]).detach().float()
                                n_va_batches += 1
                        break
                    except Exception as exc:
                        if not _is_cuda_oom(exc):
                            raise
                        optimizer.zero_grad(set_to_none=True)
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        if self.stop_event.is_set():
                            stopped_mid_epoch = True
                            break
                        if eff_bs <= 2:
                            raise RuntimeError(_format_oom_error(exc, eff_bs, stage_label)) from exc
                        prev_bs = eff_bs
                        eff_bs = max(2, eff_bs // 2)
                        oom_bs_override[k_roll] = eff_bs
                        self._emit(
                            {
                                "type": "status",
                                "level": "warn",
                                "effective_batch_size": eff_bs,
                                "oom_notice": f"VRAM 不足のため {stage_label} のバッチサイズを {prev_bs} → {eff_bs} に自動縮小しました",
                                "message": f"VRAM 不足を検知したため {stage_label} のバッチサイズを {prev_bs} → {eff_bs} に縮小して再試行中...",
                            }
                        )

                if stopped_mid_epoch:
                    break

                # Single synchronization point per epoch for loss readouts + exact elapsed timing
                tr_avg = round(float(tr_loss_sum.item()) / max(1, n_tr_batches), 5) if n_tr_batches else 0.0
                tr1_avg = round(float(tr_1step_sum.item()) / max(1, n_tr_batches), 5) if n_tr_batches else tr_avg
                va_avg = round(float(val_loss_sum.item()) / max(1, n_va_batches), 5) if n_va_batches else tr_avg
                va1_avg = round(float(val_1step_sum.item()) / max(1, n_va_batches), 5) if n_va_batches else va_avg
                ep_sec = round(max(1e-3, time.perf_counter() - ep_t0), 3)
                samples_per_sec = round(n_tr_samples / ep_sec, 1) if n_tr_samples > 0 else 0.0
                ep_secs.append(ep_sec)
                ep_sps.append(samples_per_sec)

                # Evaluate plateau reduction using 1-step val loss to avoid Rollout k-step jump artifacts
                if lr_cfg.type == "plateau" and ep > lr_cfg.warmup_epochs:
                    reduced = plateau_state.step(va1_avg)
                    if reduced:
                        self._emit(
                            {
                                "type": "status",
                                "level": "info",
                                "message": (
                                    f"Epoch {ep}: Val 1-step Loss が {lr_cfg.plateau_patience} ep "
                                    f"停滞したため LR を ×{lr_cfg.plateau_factor} に減衰しました"
                                ),
                            }
                        )

                lr_end_out = float(f"{ep_lr_end:.6g}")
                lr_start_out = float(f"{(ep_lr_start if ep_lr_start is not None else ep_lr_end):.6g}")

                # Quick 6-case rollout check during training for live RMSE/ACC curves
                self._emit(
                    {
                        "type": "progress",
                        "mode": "real-pytorch",
                        "epoch": ep,
                        "total_epochs": epochs,
                        "batch": n_tr_batches,
                        "total_batches": n_batches_ep,
                        "phase": "quick_eval",
                        "rollout_steps": k_roll,
                        "stage": stage_label,
                        "effective_batch_size": eff_bs,
                        "elapsed_sec": round(time.perf_counter() - ep_t0, 1),
                        "progress": round(((ep - 1) + 0.96) / max(1, epochs), 4),
                    }
                )
                quick_ver = run_verification(
                    model,
                    pack,
                    device,
                    max_lead_hours=120,
                    max_inits=6,
                    include_regional_curves=False,
                )
                v0 = quick_ver["primary_variable"]
                v0_data = quick_ver["per_variable"][v0]
                lh_list = quick_ver["lead_hours"]
                idx72 = lh_list.index(72) if 72 in lh_list else len(lh_list) - 1
                rmse72 = v0_data["model_rmse"][idx72]
                acc72 = v0_data["model_acc"][idx72]

                ep_rec = {
                    "epoch": ep,
                    "rollout_steps": k_roll,
                    "train_loss": tr_avg,
                    "val_loss": va_avg,
                    "train_loss_1step": tr1_avg,
                    "val_loss_1step": va1_avg,
                    "stage": stage_label,
                    "lr": lr_end_out,
                    "lr_start": lr_start_out,
                    "rmse_72h": rmse72,
                    "acc_72h": acc72,
                    "epoch_sec": ep_sec,
                    "samples_per_sec": samples_per_sec,
                }
                loss_history.append(ep_rec)

                lead_72_key = str(72 if 72 in quick_ver["headline_hours"] else quick_ver["headline_hours"][-1])
                lead_72_block = v0_data["by_lead"][lead_72_key]

                self._emit(
                    {
                        "type": "epoch",
                        "mode": "real-pytorch",
                        "epoch": ep,
                        "total_epochs": epochs,
                        "rollout_steps": k_roll,
                        "progress": round(prog, 3),
                        "stage": stage_label,
                        "train_loss": tr_avg,
                        "val_loss": va_avg,
                        "train_loss_1step": tr1_avg,
                        "val_loss_1step": va1_avg,
                        "lr": lr_end_out,
                        "lr_start": lr_start_out,
                        "rmse_72h": rmse72,
                        "acc_72h": acc72,
                        "effective_batch_size": eff_bs,
                        "epoch_sec": ep_sec,
                        "samples_per_sec": samples_per_sec,
                        "data_residency": batcher.residency,
                        "amp_mode": amp_mode,
                        "metrics": {
                            "lead_hours": lh_list,
                            "model_rmse": v0_data["model_rmse"],
                            "persistence_rmse": v0_data["persistence_rmse"],
                            "climatology_rmse": v0_data["climatology_rmse"],
                            "model_acc": v0_data["model_acc"],
                            "persistence_acc": v0_data["persistence_acc"],
                            "wavenumbers": quick_ver["wavenumbers"],
                            "truth_spectrum": lead_72_block["truth_spectrum"],
                            "pred_spectrum": lead_72_block["pred_spectrum"],
                            "seam_penalty": 0.0,
                            "blur_factor": round(1.0 - v0_data["activity_ratio"][idx72], 2),
                        },
                    }
                )

            if self.stop_event.is_set() and total_completed_batches == 0:
                self._emit(
                    {
                        "type": "error",
                        "message": "学習は 1 バッチも完了する前に停止されました（チェックポイントは保存されていません）。",
                    }
                )
                return

            # Full post-training WeatherBench verification on held-out Test set (24 inits)
            self._emit(
                {
                    "type": "progress",
                    "mode": "real-pytorch",
                    "epoch": len(loss_history),
                    "total_epochs": epochs,
                    "batch": 0,
                    "total_batches": 0,
                    "phase": "full_eval",
                    "stage": "テストデータ フル検証中",
                    "progress": 0.99,
                }
            )
            self._emit({"type": "status", "level": "info", "message": "テストデータでフル検証 (Verification) を実行中..."})
            n_eval_inits = int(self.train_cfg.get("eval_inits", 24))
            full_ver = run_verification(model, pack, device, max_lead_hours=120, max_inits=n_eval_inits)

            # Save Run Artifact (checkpoint + metadata + verification report)
            run_dir = self.work_dir / "runs" / self.run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), run_dir / "model.pt")

            v0 = full_ver["primary_variable"]
            v0d = full_ver["per_variable"][v0]
            lh_list = full_ver["lead_hours"]
            idx72 = lh_list.index(72) if 72 in lh_list else len(lh_list) - 1
            train_cfg_saved = dict(self.train_cfg)
            train_cfg_saved["epochs"] = epochs
            train_cfg_saved["rollout_schedule"] = self.rollout_stages
            train_cfg_saved["loss_config"] = loss_cfg.model_dump()
            train_cfg_saved["lr_schedule"] = lr_cfg.model_dump()
            train_cfg_saved["weight_decay"] = weight_decay
            train_cfg_saved["grad_clip"] = grad_clip
            perf_meta = {
                "data_residency": batcher.residency,
                "amp_mode": amp_mode,
                "gpu_name": gpu_name,
                "avg_epoch_sec": round(float(np.mean(ep_secs)), 3) if ep_secs else 0.0,
                "avg_samples_per_sec": round(float(np.mean(ep_sps)), 1) if ep_sps else 0.0,
            }
            meta = {
                "run_id": self.run_id,
                "run_name": str(self.train_cfg.get("run_name", "") or "").strip()[:80],
                "run_note": str(self.train_cfg.get("run_note", "") or ""),
                "folder": str(self.train_cfg.get("folder", "") or "").strip()[:48],
                "mode": "real-pytorch",
                "pack_id": self.pack_id,
                "model_name": self.ir.name,
                "model_description": self.ir.description,
                "device": str(device),
                "total_params": total_params,
                "ln_style": model.validation.ln_style,
                "head_mode": model.validation.head_mode,
                "pad_modes": model.validation.pad_modes,
                "variables": pack.variables,
                "loss_summary": summarize_loss_config(loss_cfg),
                "lr_summary": summarize_lr_schedule(train_cfg_saved),
                "train_config": train_cfg_saved,
                "dataset_config": eff_cfg.model_dump(),
                "perf": perf_meta,
                "ir": self.ir.model_dump(),
                "loss_history": loss_history,
                "duration_sec": round(time.time() - t0, 1),
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "headline": {
                    "variable": v0,
                    "unit": v0d["unit"],
                    "rmse_72h": v0d["model_rmse"][idx72],
                    "persistence_rmse_72h": v0d["persistence_rmse"][idx72],
                    "acc_72h": v0d["model_acc"][idx72],
                    "acc_06_hours": v0d["acc_06_hours"],
                    "activity_72h": v0d["activity_ratio"][idx72],
                },
            }
            (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            (run_dir / "verification.json").write_text(json.dumps(full_ver, ensure_ascii=False), encoding="utf-8")

            lead_72_key = str(72 if 72 in full_ver["headline_hours"] else full_ver["headline_hours"][-1])
            lead_72_block = v0d["by_lead"][lead_72_key]
            self._emit(
                {
                    "type": "done",
                    "mode": "real-pytorch",
                    "run_id": self.run_id,
                    "duration_sec": meta["duration_sec"],
                    "data_residency": batcher.residency,
                    "amp_mode": amp_mode,
                    "gpu_name": gpu_name,
                    "verification": full_ver,
                    "metrics": {
                        "lead_hours": lh_list,
                        "model_rmse": v0d["model_rmse"],
                        "persistence_rmse": v0d["persistence_rmse"],
                        "climatology_rmse": v0d["climatology_rmse"],
                        "model_acc": v0d["model_acc"],
                        "persistence_acc": v0d["persistence_acc"],
                        "wavenumbers": full_ver["wavenumbers"],
                        "truth_spectrum": lead_72_block["truth_spectrum"],
                        "pred_spectrum": lead_72_block["pred_spectrum"],
                        "seam_penalty": 0.0,
                        "blur_factor": round(1.0 - v0d["activity_ratio"][idx72], 2),
                    },
                }
            )
        except Exception as exc:
            msg = (
                _format_oom_error(exc, 1, "検証/初期化")
                if _is_cuda_oom(exc)
                else (str(exc) if isinstance(exc, RuntimeError) and "VRAM" in str(exc) else f"{type(exc).__name__}: {exc}")
            )
            self._emit({"type": "error", "message": msg})
        finally:
            with self._lock:
                self.done = True


def _enrich_run_meta(m: dict[str, Any], include_ir: bool = False) -> dict[str, Any]:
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


def list_saved_runs(work_dir: Path) -> list[dict[str, Any]]:
    runs_root = work_dir / "runs"
    if not runs_root.exists():
        return []
    out: list[dict[str, Any]] = []
    for d in sorted(runs_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        mf = d / "meta.json"
        if d.is_dir() and mf.exists():
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
                out.append(_enrich_run_meta(m, include_ir=False))
            except Exception:
                continue
    return out
