import {
  FORCING_FEATURE_OPTIONS,
  STATIC_FEATURE_OPTIONS,
  resolveForcingFeatures,
  resolveStaticFeatures,
  type SavedRunMeta,
  type VerificationReport,
  type VerificationVarReport,
} from '../../types/modelIr';

export const COMPARE_COLORS = [
  '#0b66a3', // Cobalt Blue
  '#c85a00', // Warm Orange
  '#0e7c7b', // Deep Teal
  '#7c3aed', // Violet
  '#b91c1c', // Crimson
  '#a16207', // Ochre
  '#be185d', // Magenta
  '#047857', // Emerald
  '#334155', // Slate
  '#2563eb', // Royal Blue
];

export interface ComparedRunEntry {
  id: string;
  meta: SavedRunMeta;
  ver: VerificationReport;
  vr: VerificationVarReport;
  color: string;
}

export function runDisplayName(meta?: SavedRunMeta | null): string {
  if (!meta) return '';
  return meta.run_name?.trim() || meta.model_name;
}

export function runChartLabel(meta?: SavedRunMeta | null): string {
  if (!meta) return '';
  if (meta.run_name?.trim()) return meta.run_name.trim();
  const suffix = meta.run_id.slice(-6);
  return `${meta.model_name} (${suffix})`;
}

export function formatHistorySteps(meta: SavedRunMeta): string {
  const dc = meta.dataset_config;
  const h = dc?.history_steps ?? 2;
  const stepH = dc?.step_hours ?? 6;
  return `${h} step (${h * stepH}h)`;
}

export function formatFeaturesList(meta: SavedRunMeta): { staticStr: string; forcingStr: string } {
  const dc = meta.dataset_config;
  if (!dc) return { staticStr: '—', forcingStr: '—' };
  const sKeys = resolveStaticFeatures(dc);
  const fKeys = resolveForcingFeatures(dc);
  const sStr = sKeys.length
    ? sKeys.map((k) => STATIC_FEATURE_OPTIONS.find((o) => o.key === k)?.shortLabel ?? k).join(', ')
    : 'OFF';
  const fStr = fKeys.length
    ? fKeys.map((k) => FORCING_FEATURE_OPTIONS.find((o) => o.key === k)?.shortLabel ?? k).join(', ')
    : 'OFF';
  return { staticStr: sStr, forcingStr: fStr };
}

export function fmtVal(v: number | null, defaultDec = 2): string {
  if (v === null || !Number.isFinite(v)) return '—';
  const av = Math.abs(v);
  if (av > 0 && av < 0.05) return v.toFixed(4);
  if (av > 0 && av < 1.0 && defaultDec === 2) return v.toFixed(3);
  return v.toFixed(defaultDec);
}

export function fmtSigned(v: number, defaultDec = 2): string {
  const sign = v > 0 ? '+' : '';
  return `${sign}${fmtVal(v, defaultDec)}`;
}
