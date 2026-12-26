"""Unit tests for torch-free LR scheduling engine."""

from __future__ import annotations

import math
import unittest

from weather_toy.train.lr_schedule import (
    LRScheduleConfig,
    PlateauLRState,
    build_stage_spans,
    compute_batch_lr,
    format_lr_compact,
    resolve_lr_schedule_config,
    resolve_rollout_schedule_with_stages,
    summarize_lr_schedule,
)


class TestLRScheduleConfig(unittest.TestCase):
    def test_defaults_backward_compatible(self) -> None:
        cfg = resolve_lr_schedule_config(None)
        self.assertEqual(cfg.type, "cosine")
        self.assertAlmostEqual(cfg.min_lr_ratio, 0.05)
        self.assertAlmostEqual(cfg.warmup_epochs, 0.0)
        self.assertEqual(cfg.stage_decay_mode, "global")
        self.assertFalse(cfg.use_stage_lr_scales)
        self.assertAlmostEqual(cfg.plateau_factor, 0.5)
        self.assertEqual(cfg.plateau_patience, 2)

    def test_clamping_and_invalid_values(self) -> None:
        cfg = resolve_lr_schedule_config(
            {
                "type": "invalid",
                "min_lr_ratio": 2.5,
                "warmup_epochs": -3.0,
                "stage_decay_mode": "unknown",
                "use_stage_lr_scales": 1,
                "plateau_factor": 0.99,
                "plateau_patience": 0,
            }
        )
        self.assertEqual(cfg.type, "cosine")
        self.assertEqual(cfg.stage_decay_mode, "global")
        self.assertEqual(cfg.min_lr_ratio, 1.0)
        self.assertEqual(cfg.warmup_epochs, 0.0)
        self.assertTrue(cfg.use_stage_lr_scales)
        self.assertEqual(cfg.plateau_factor, 0.95)
        self.assertEqual(cfg.plateau_patience, 1)


class TestRolloutStageResolution(unittest.TestCase):
    def test_preserves_and_clamps_lr_scale(self) -> None:
        stages, plan = resolve_rollout_schedule_with_stages(
            {
                "rollout_curriculum": True,
                "rollout_schedule": [
                    {"steps": 1, "epochs": 4, "lr_scale": 1.0},
                    {"steps": 2, "epochs": 3, "lr_scale": 0.3},
                    {"steps": 4, "epochs": 2, "lr_scale": 100.0},
                    {"steps": 8, "epochs": 1, "lr_scale": 0.0},
                ],
            }
        )
        self.assertEqual(len(plan), 10)
        self.assertEqual(stages[0]["lr_scale"], 1.0)
        self.assertAlmostEqual(stages[1]["lr_scale"], 0.3)
        self.assertAlmostEqual(stages[2]["lr_scale"], 10.0)
        self.assertAlmostEqual(stages[3]["lr_scale"], 0.001)

    def test_legacy_fallback_assigns_unit_scale(self) -> None:
        stages, plan = resolve_rollout_schedule_with_stages(
            {"rollout_curriculum": True, "epochs": 12}
        )
        self.assertEqual(len(plan), 12)
        self.assertTrue(all(s["lr_scale"] == 1.0 for s in stages))

        off_stages, off_plan = resolve_rollout_schedule_with_stages(
            {"rollout_curriculum": False, "epochs": 8}
        )
        self.assertEqual(off_stages, [{"steps": 1, "epochs": 8, "lr_scale": 1.0}])
        self.assertEqual(off_plan, [1] * 8)


class TestComputeBatchLR(unittest.TestCase):
    def test_global_cosine_no_warmup(self) -> None:
        cfg = LRScheduleConfig(type="cosine", min_lr_ratio=0.05, warmup_epochs=0.0)
        spans = build_stage_spans([{"steps": 1, "epochs": 4}, {"steps": 2, "epochs": 4}])
        lr0 = compute_batch_lr(1e-3, cfg, spans, 1, 0, 10)
        self.assertAlmostEqual(lr0, 1e-3, places=12)

        lr_mid = compute_batch_lr(1e-3, cfg, spans, 5, 0, 10)
        self.assertAlmostEqual(lr_mid, 1e-3 * 0.525, places=12)

        lr_last = compute_batch_lr(1e-3, cfg, spans, 8, 999, 1000)
        self.assertAlmostEqual(lr_last, 1e-3 * 0.05, delta=1e-6)

    def test_per_stage_cosine_restarts_and_warms_stage0_only(self) -> None:
        cfg = LRScheduleConfig(
            type="cosine",
            min_lr_ratio=0.1,
            warmup_epochs=1.0,
            stage_decay_mode="per_stage",
            use_stage_lr_scales=True,
        )
        spans = build_stage_spans(
            [
                {"steps": 1, "epochs": 4, "lr_scale": 1.0},
                {"steps": 2, "epochs": 4, "lr_scale": 0.5},
            ]
        )
        # Stage 0 batch 0 starts at non-zero warmup value (1/10)
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg, spans, 1, 0, 10), 1e-4, places=12)
        # Stage 0 epoch 2 starts at peak 1e-3 (continuity across warmup->decay boundary)
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg, spans, 2, 0, 10), 1e-3, places=12)
        # Stage 1 epoch 5 starts immediately at base_lr * 0.5 = 5e-4 (no warmup)
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg, spans, 5, 0, 10), 5e-4, places=12)
        # Stage 1 decays toward 5e-4 * 0.1 = 5e-5
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg, spans, 8, 999, 1000), 5e-5, delta=1e-6)

    def test_fractional_warmup_constant(self) -> None:
        cfg = LRScheduleConfig(type="constant", warmup_epochs=0.5)
        spans = build_stage_spans([{"steps": 1, "epochs": 4}])
        # 10 batches/ep -> warmup spans first 5 batches (0..4)
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg, spans, 1, 0, 10), 2e-4, places=12)
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg, spans, 1, 4, 10), 1e-3, places=12)
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg, spans, 1, 5, 10), 1e-3, places=12)
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg, spans, 4, 9, 10), 1e-3, places=12)

    def test_stage_lr_scales_toggle_off_ignores_scales(self) -> None:
        spans = build_stage_spans(
            [
                {"steps": 1, "epochs": 2, "lr_scale": 1.0},
                {"steps": 2, "epochs": 2, "lr_scale": 0.25},
            ]
        )
        cfg_off = LRScheduleConfig(type="constant", use_stage_lr_scales=False)
        cfg_on = LRScheduleConfig(type="constant", use_stage_lr_scales=True)
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg_off, spans, 3, 0, 5), 1e-3, places=12)
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg_on, spans, 3, 0, 5), 2.5e-4, places=12)

    def test_oom_retry_idempotency(self) -> None:
        cfg = LRScheduleConfig(type="cosine", min_lr_ratio=0.05, warmup_epochs=0.5)
        spans = build_stage_spans([{"steps": 1, "epochs": 4}])
        # Same epoch 2 start LR regardless of batch count doubling from OOM retry
        lr_bs32 = compute_batch_lr(1e-3, cfg, spans, 2, 0, 10)
        lr_bs16 = compute_batch_lr(1e-3, cfg, spans, 2, 0, 20)
        self.assertAlmostEqual(lr_bs32, lr_bs16, places=12)
        # Midpoint of epoch 2 also aligns identically
        self.assertAlmostEqual(
            compute_batch_lr(1e-3, cfg, spans, 2, 5, 10),
            compute_batch_lr(1e-3, cfg, spans, 2, 10, 20),
            places=12,
        )

    def test_plateau_with_warmup(self) -> None:
        cfg = LRScheduleConfig(type="plateau", min_lr_ratio=0.1, warmup_epochs=1.0)
        spans = build_stage_spans([{"steps": 1, "epochs": 6}])
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg, spans, 1, 0, 4, plateau_mult=1.0), 2.5e-4, places=12)
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg, spans, 3, 0, 4, plateau_mult=0.5), 5e-4, places=12)
        # Respects min_lr_ratio floor
        self.assertAlmostEqual(compute_batch_lr(1e-3, cfg, spans, 5, 0, 4, plateau_mult=0.01), 1e-4, places=12)


class TestPlateauLRState(unittest.TestCase):
    def test_improvement_patience_and_floor(self) -> None:
        st = PlateauLRState(factor=0.5, patience=2, min_ratio=0.3)
        self.assertFalse(st.step(1.0))
        self.assertFalse(st.step(0.9))
        self.assertFalse(st.step(0.91))  # bad=1
        self.assertTrue(st.step(0.92))   # bad=2 -> reduce to 0.5
        self.assertAlmostEqual(st.multiplier, 0.5, places=12)
        self.assertEqual(st.bad_epochs, 0)
        self.assertEqual(st.reductions, 1)

        # Non-finite values are ignored
        self.assertFalse(st.step(float("nan")))
        self.assertFalse(st.step(float("inf")))

        # Next reduction clamped to min_ratio=0.3
        self.assertFalse(st.step(0.95))
        self.assertTrue(st.step(0.96))
        self.assertAlmostEqual(st.multiplier, 0.3, places=12)

        # Already at floor -> returns False
        self.assertFalse(st.step(0.97))
        self.assertFalse(st.step(0.98))
        self.assertAlmostEqual(st.multiplier, 0.3, places=12)
        self.assertEqual(st.reductions, 2)


class TestFormatAndSummarize(unittest.TestCase):
    def test_format_lr_compact(self) -> None:
        self.assertEqual(format_lr_compact(0.0), "0")
        self.assertEqual(format_lr_compact(1e-3), "1e-3")
        self.assertEqual(format_lr_compact(3e-4), "3e-4")
        self.assertEqual(format_lr_compact(0.05), "0.05")
        self.assertTrue(math.isfinite(float(format_lr_compact(2.5e-4))))

    def test_summarize_variants(self) -> None:
        self.assertEqual(
            summarize_lr_schedule({"rollout_curriculum": False, "epochs": 8}),
            "Cosine (1→0.05×)",
        )
        self.assertEqual(
            summarize_lr_schedule(
                {
                    "rollout_curriculum": False,
                    "epochs": 8,
                    "lr_schedule": {"type": "constant", "warmup_epochs": 1.0},
                }
            ),
            "固定 (w=1ep)",
        )
        self.assertEqual(
            summarize_lr_schedule(
                {
                    "rollout_curriculum": True,
                    "rollout_schedule": [
                        {"steps": 1, "epochs": 4, "lr_scale": 1.0},
                        {"steps": 2, "epochs": 4, "lr_scale": 0.5},
                    ],
                    "lr_schedule": {
                        "type": "cosine",
                        "warmup_epochs": 0.5,
                        "min_lr_ratio": 0.05,
                        "stage_decay_mode": "per_stage",
                        "use_stage_lr_scales": True,
                    },
                }
            ),
            "Cosine (stage, w=0.5ep, 1→0.05×) · StageLR[1×→0.5×]",
        )
        self.assertEqual(
            summarize_lr_schedule(
                {
                    "rollout_curriculum": False,
                    "epochs": 10,
                    "lr_schedule": {
                        "type": "plateau",
                        "plateau_factor": 0.5,
                        "plateau_patience": 3,
                        "min_lr_ratio": 0.05,
                    },
                }
            ),
            "Plateau (×0.5, p=3, min=0.05×)",
        )


if __name__ == "__main__":
    unittest.main()
