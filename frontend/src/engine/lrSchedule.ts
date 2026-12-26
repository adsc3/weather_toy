import {
  DEFAULT_LR_SCHEDULE_CONFIG,
  defaultRolloutSchedule,
  type LRScheduleConfig,
  type RolloutStage,
  type TrainConfig,
} from '../types/modelIr';

export interface StageSpan {
  stage_idx: number;
  steps: number;
  epochs: number;
  start_ep: number;
  end_ep: number;
  lr_scale: number;
}

function clampFloat(val: unknown, fallback: number, lo: number, hi: number): number {
  const f = typeof val === 'number' ? val : Number(val);
  if (!Number.isFinite(f)) return fallback;
  return Math.max(lo, Math.min(hi, f));
}

function clampInt(val: unknown, fallback: number, lo: number, hi: number): number {
  const n = Math.trunc(typeof val === 'number' ? val : Number(val));
  if (!Number.isFinite(n)) return fallback;
  return Math.max(lo, Math.min(hi, n));
}

export function resolveLRScheduleConfig(raw?: Partial<LRScheduleConfig> | null): LRScheduleConfig {
  if (!raw) return { ...DEFAULT_LR_SCHEDULE_CONFIG };
  const schedType =
    raw.type === 'cosine' || raw.type === 'constant' || raw.type === 'plateau'
      ? raw.type
      : 'cosine';
  const stageDecayMode =
    raw.stage_decay_mode === 'global' || raw.stage_decay_mode === 'per_stage'
      ? raw.stage_decay_mode
      : 'global';
  return {
    type: schedType,
    min_lr_ratio: clampFloat(raw.min_lr_ratio ?? 0.05, 0.05, 0, 1),
    warmup_epochs: clampFloat(raw.warmup_epochs ?? 0, 0, 0, 200),
    stage_decay_mode: stageDecayMode,
    use_stage_lr_scales: Boolean(raw.use_stage_lr_scales ?? false),
    plateau_factor: clampFloat(raw.plateau_factor ?? 0.5, 0.5, 0.05, 0.95),
    plateau_patience: clampInt(raw.plateau_patience ?? 2, 2, 1, 50),
  };
}

export function resolveEffectiveStages(tc?: Partial<TrainConfig> | null): RolloutStage[] {
  if (!tc) return [{ steps: 1, epochs: 12, lr_scale: 1 }];
  const rolloutCurr = Boolean(tc.rollout_curriculum ?? true);
  const rawSched = tc.rollout_schedule;
  if (rolloutCurr && Array.isArray(rawSched) && rawSched.length > 0) {
    const out: RolloutStage[] = [];
    let total = 0;
    for (const s of rawSched) {
      const k = clampInt(s.steps, 1, 1, 12);
      let ep = clampInt(s.epochs, 1, 1, 100);
      if (total + ep > 200) ep = Math.max(0, 200 - total);
      if (ep <= 0) break;
      out.push({
        steps: k,
        epochs: ep,
        lr_scale: clampFloat(s.lr_scale ?? 1, 1, 0.001, 10),
      });
      total += ep;
    }
    if (out.length > 0) return out;
  }
  const n = clampInt(tc.epochs ?? 12, 12, 1, 200);
  if (!rolloutCurr || n < 4) return [{ steps: 1, epochs: n, lr_scale: 1 }];
  return defaultRolloutSchedule(n).map((s) => ({ ...s, lr_scale: 1 }));
}

export function buildStageSpans(stages: RolloutStage[]): StageSpan[] {
  const spans: StageSpan[] = [];
  let cur = 0;
  for (let i = 0; i < stages.length; i++) {
    const s = stages[i];
    const ep = Math.max(1, Math.trunc(s.epochs || 1));
    const k = Math.max(1, Math.trunc(s.steps || 1));
    const scale = clampFloat(s.lr_scale ?? 1, 1, 0.001, 10);
    spans.push({
      stage_idx: i,
      steps: k,
      epochs: ep,
      start_ep: cur,
      end_ep: cur + ep,
      lr_scale: scale,
    });
    cur += ep;
  }
  if (spans.length === 0) {
    spans.push({
      stage_idx: 0,
      steps: 1,
      epochs: 1,
      start_ep: 0,
      end_ep: 1,
      lr_scale: 1,
    });
  }
  return spans;
}

export function resolveEffectiveStageSpans(tc?: Partial<TrainConfig> | null): StageSpan[] {
  return buildStageSpans(resolveEffectiveStages(tc));
}

export function computeScheduledLR(
  baseLr: number,
  cfg: LRScheduleConfig,
  stageSpans: StageSpan[],
  epoch1Idx: number,
  batchIdx: number,
  numBatches: number,
  plateauMult = 1
): number {
  const safeBase = Math.max(1e-8, Number(baseLr) || 3e-4);
  const nB = Math.max(1, Math.trunc(numBatches));
  const bi = Math.max(0, Math.min(nB - 1, Math.trunc(batchIdx)));
  const ep0 = Math.max(0, Math.trunc(epoch1Idx) - 1);

  const spans = stageSpans.length > 0 ? stageSpans : buildStageSpans([]);
  const totalEpochs = Math.max(1, spans.reduce((acc, s) => acc + s.epochs, 0));
  let st = spans[spans.length - 1];
  for (const s of spans) {
    if (s.start_ep <= ep0 && ep0 < s.end_ep) {
      st = s;
      break;
    }
  }

  const stageScale = cfg.use_stage_lr_scales ? st.lr_scale : 1;
  const tDecay = ep0 + bi / nB;
  const tWarm = ep0 + (bi + 1) / nB;
  const r = cfg.min_lr_ratio;

  let mult = 1;
  if (cfg.type === 'constant') {
    const w = Math.min(cfg.warmup_epochs, totalEpochs);
    mult = w > 0 && tDecay < w ? Math.min(1, tWarm / w) : 1;
  } else if (cfg.type === 'plateau') {
    const w = Math.min(cfg.warmup_epochs, totalEpochs);
    const warmMult = w > 0 && tDecay < w ? Math.min(1, tWarm / w) : 1;
    const pMult = Math.max(r, plateauMult);
    mult = pMult * warmMult;
  } else {
    // cosine
    if (cfg.stage_decay_mode === 'per_stage' && spans.length >= 2) {
      const horizon = st.epochs;
      const tlDecay = Math.max(0, tDecay - st.start_ep);
      const tlWarm = Math.max(0, tWarm - st.start_ep);
      const w = st.stage_idx === 0 ? Math.min(cfg.warmup_epochs, horizon) : 0;
      if (w > 0 && tlDecay < w) {
        mult = Math.min(1, tlWarm / w);
      } else {
        const u = Math.min(1, Math.max(0, (tlDecay - w) / Math.max(1e-9, horizon - w)));
        mult = r + (1 - r) * 0.5 * (1 + Math.cos(Math.PI * u));
      }
    } else {
      const horizon = totalEpochs;
      const w = Math.min(cfg.warmup_epochs, horizon);
      if (w > 0 && tDecay < w) {
        mult = Math.min(1, tWarm / w);
      } else {
        const u = Math.min(1, Math.max(0, (tDecay - w) / Math.max(1e-9, horizon - w)));
        mult = r + (1 - r) * 0.5 * (1 + Math.cos(Math.PI * u));
      }
    }
  }

  return Math.max(1e-10, safeBase * stageScale * mult);
}

export function sampleLRPreviewCurve(
  tc: TrainConfig,
  samplesPerEpoch = 12
): {
  points: Array<{ x: number; y: number }>;
  stageBoundaries: Array<{ x: number; label: string }>;
  totalEpochs: number;
  maxLr: number;
  minLr: number;
  floorLr: number;
} {
  const cfg = resolveLRScheduleConfig(tc.lr_schedule);
  const spans = resolveEffectiveStageSpans(tc);
  const totalEpochs = Math.max(1, spans.reduce((acc, s) => acc + s.epochs, 0));
  const baseLr = Math.max(1e-8, Number(tc.learning_rate) || 3e-4);
  const points: Array<{ x: number; y: number }> = [];

  for (let ep = 1; ep <= totalEpochs; ep++) {
    for (let bi = 0; bi < samplesPerEpoch; bi++) {
      const y = computeScheduledLR(baseLr, cfg, spans, ep, bi, samplesPerEpoch, 1);
      points.push({ x: (ep - 1) + bi / samplesPerEpoch, y });
    }
    if (ep === totalEpochs) {
      const yEnd = computeScheduledLR(
        baseLr,
        cfg,
        spans,
        ep,
        samplesPerEpoch - 1,
        samplesPerEpoch,
        1
      );
      points.push({ x: totalEpochs, y: yEnd });
    }
  }

  const stageBoundaries = spans.slice(1).map((s) => ({
    x: s.start_ep,
    label: `${s.steps}st`,
  }));

  const ys = points.map((p) => p.y);
  const maxLr = ys.length > 0 ? Math.max(...ys) : baseLr;
  const minLr = ys.length > 0 ? Math.min(...ys) : baseLr * cfg.min_lr_ratio;
  const floorLr = baseLr * cfg.min_lr_ratio;

  return { points, stageBoundaries, totalEpochs, maxLr, minLr, floorLr };
}

export function formatLRCompact(lr: number): string {
  if (!Number.isFinite(lr) || lr === 0) return '0';
  const absLr = Math.abs(lr);
  if (absLr < 0.01 || absLr >= 100) {
    const [mantissa, exp] = lr.toExponential(2).split('e');
    const mClean = mantissa.replace(/\.?0+$/, '');
    const eInt = parseInt(exp, 10);
    return `${mClean}e${eInt}`;
  }
  return Number(lr.toPrecision(4)).toString();
}

function fmtNumClean(v: number): string {
  return Number(v.toPrecision(3)).toString();
}

export function shortScheduleBadge(tc?: Partial<TrainConfig> | null): string {
  const cfg = resolveLRScheduleConfig(tc?.lr_schedule);
  const stages = resolveEffectiveStages(tc);
  const hasMulti = stages.length >= 2;
  if (cfg.type === 'constant') return '固定';
  if (cfg.type === 'plateau') return 'Plateau';
  if (cfg.stage_decay_mode === 'per_stage' && hasMulti) return 'Cosine/st';
  return 'Cosine';
}

export function summarizeLRSchedule(tc?: Partial<TrainConfig> | null): string {
  const cfg = resolveLRScheduleConfig(tc?.lr_schedule);
  const stages = resolveEffectiveStages(tc);
  const hasMulti = stages.length >= 2;

  const parts: string[] = [];
  if (cfg.warmup_epochs > 0) parts.push(`w=${fmtNumClean(cfg.warmup_epochs)}ep`);

  let base: string;
  if (cfg.type === 'constant') {
    base = parts.length > 0 ? `固定 (${parts.join(', ')})` : '固定';
  } else if (cfg.type === 'plateau') {
    const pParts = [
      ...parts,
      `×${fmtNumClean(cfg.plateau_factor)}`,
      `p=${cfg.plateau_patience}`,
      `min=${fmtNumClean(cfg.min_lr_ratio)}×`,
    ];
    base = `Plateau (${pParts.join(', ')})`;
  } else {
    const cParts: string[] = [];
    if (cfg.stage_decay_mode === 'per_stage' && hasMulti) cParts.push('stage');
    cParts.push(...parts);
    cParts.push(`1→${fmtNumClean(cfg.min_lr_ratio)}×`);
    base = `Cosine (${cParts.join(', ')})`;
  }

  if (cfg.use_stage_lr_scales && hasMulti) {
    const scalesStr = stages.map((s) => `${fmtNumClean(s.lr_scale ?? 1)}×`).join('→');
    base = `${base} · StageLR[${scalesStr}]`;
  }
  return base;
}

export function isAdvancedTrainModified(tc: TrainConfig): boolean {
  const cfg = resolveLRScheduleConfig(tc.lr_schedule);
  const wd = tc.weight_decay ?? 1e-4;
  const clip = tc.grad_clip ?? 1.0;
  const seed = tc.seed ?? 42;
  const stages = resolveEffectiveStages(tc);
  const hasCustomStageScale =
    cfg.use_stage_lr_scales &&
    stages.length >= 2 &&
    stages.some((s) => Math.abs((s.lr_scale ?? 1) - 1) > 1e-6);

  return (
    cfg.type !== 'cosine' ||
    Math.abs(cfg.min_lr_ratio - 0.05) > 1e-6 ||
    cfg.warmup_epochs > 0 ||
    (cfg.stage_decay_mode === 'per_stage' && stages.length >= 2) ||
    hasCustomStageScale ||
    cfg.use_stage_lr_scales ||
    Math.abs(cfg.plateau_factor - 0.5) > 1e-6 ||
    cfg.plateau_patience !== 2 ||
    Math.abs(wd - 1e-4) > 1e-9 ||
    Math.abs(clip - 1.0) > 1e-6 ||
    seed !== 42
  );
}

export function summarizeAdvancedTrainDiff(tc: TrainConfig): string {
  const parts: string[] = [];
  const cfg = resolveLRScheduleConfig(tc.lr_schedule);
  const stages = resolveEffectiveStages(tc);
  const hasMulti = stages.length >= 2;

  if (cfg.type === 'constant') {
    parts.push(cfg.warmup_epochs > 0 ? `固定 w=${fmtNumClean(cfg.warmup_epochs)}` : '固定');
  } else if (cfg.type === 'plateau') {
    parts.push(`Plateau ×${fmtNumClean(cfg.plateau_factor)}/p${cfg.plateau_patience}`);
  } else {
    const bits: string[] = [];
    if (cfg.stage_decay_mode === 'per_stage' && hasMulti) bits.push('stage');
    if (cfg.warmup_epochs > 0) bits.push(`w=${fmtNumClean(cfg.warmup_epochs)}`);
    bits.push(`1→${fmtNumClean(cfg.min_lr_ratio)}×`);
    parts.push(`Cosine ${bits.join(' ')}`);
  }

  if (cfg.use_stage_lr_scales && hasMulti) {
    parts.push(`st[${stages.map((s) => `${fmtNumClean(s.lr_scale ?? 1)}×`).join('→')}]`);
  }

  const wd = tc.weight_decay ?? 1e-4;
  if (Math.abs(wd - 1e-4) > 1e-9) parts.push(`wd=${formatLRCompact(wd)}`);

  const clip = tc.grad_clip ?? 1.0;
  if (Math.abs(clip - 1.0) > 1e-6) parts.push(clip <= 0 ? 'clip=OFF' : `clip=${fmtNumClean(clip)}`);

  if ((tc.seed ?? 42) !== 42) parts.push(`seed=${tc.seed}`);

  return parts.join(' · ');
}

export function formatOptimizerSummary(tc?: Partial<TrainConfig> | null): string {
  const wd = tc?.weight_decay ?? 1e-4;
  const clip = tc?.grad_clip ?? 1.0;
  const seed = tc?.seed ?? 42;
  return `wd=${formatLRCompact(wd)} · clip=${clip <= 0 ? 'OFF' : fmtNumClean(clip)} · seed=${seed}`;
}

export function buildLRChartSeriesPoints(
  history: Array<{ epoch: number; lr?: number; lrStart?: number }>
): { xValues: number[]; values: number[] } {
  const xValues: number[] = [];
  const values: number[] = [];
  for (const item of history) {
    if (item.lr === undefined || !Number.isFinite(item.lr)) continue;
    const startLr = item.lrStart !== undefined && Number.isFinite(item.lrStart) ? item.lrStart : undefined;
    if (startLr !== undefined) {
      const xStart = item.epoch - 1;
      // Avoid exact duplicate X points when a jump occurs at an epoch boundary by offsetting tiny epsilon
      const lastX = xValues.length > 0 ? xValues[xValues.length - 1] : null;
      const lastY = values.length > 0 ? values[values.length - 1] : null;
      if (lastX !== null && Math.abs(lastX - xStart) < 1e-9) {
        if (lastY !== null && Math.abs(lastY - startLr) > Math.max(1e-10, lastY * 1e-3)) {
          xValues.push(xStart + 0.001);
          values.push(startLr);
        }
      } else {
        xValues.push(xStart);
        values.push(startLr);
      }
      xValues.push(item.epoch);
      values.push(item.lr);
    } else {
      xValues.push(item.epoch);
      values.push(item.lr);
    }
  }
  return { xValues, values };
}
