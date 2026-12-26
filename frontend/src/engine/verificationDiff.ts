import type {
  RegionKey,
  VerificationReport,
  VerificationVarReport,
} from '../types/modelIr';

export interface ResolvedRegionalReport {
  leadHours: number[];
  model_rmse: number[];
  persistence_rmse: number[];
  climatology_rmse: number[];
  model_acc: number[];
  persistence_acc: number[];
  model_bias: number[];
  model_mae: number[];
  activity_ratio: number[] | null;
  acc_06_hours: number | null;
  beats_persistence_until_hours: number | null;
  isPartialFallback: boolean;
}

export function resolveRegionalReport(
  ver: VerificationReport,
  vr: VerificationVarReport,
  region: RegionKey
): ResolvedRegionalReport {
  if (region === 'global') {
    return {
      leadHours: ver.lead_hours,
      model_rmse: vr.model_rmse,
      persistence_rmse: vr.persistence_rmse,
      climatology_rmse: vr.climatology_rmse,
      model_acc: vr.model_acc,
      persistence_acc: vr.persistence_acc,
      model_bias: vr.model_bias,
      model_mae: vr.model_mae,
      activity_ratio: vr.activity_ratio,
      acc_06_hours: vr.acc_06_hours,
      beats_persistence_until_hours: vr.beats_persistence_until_hours,
      isPartialFallback: false,
    };
  }

  const regional = vr.by_region?.[region];
  if (regional) {
    return {
      leadHours: ver.lead_hours,
      model_rmse: regional.model_rmse,
      persistence_rmse: regional.persistence_rmse,
      climatology_rmse: regional.climatology_rmse,
      model_acc: regional.model_acc,
      persistence_acc: regional.persistence_acc,
      model_bias: regional.model_bias,
      model_mae: regional.model_mae,
      activity_ratio: regional.activity_ratio,
      acc_06_hours: regional.acc_06_hours,
      beats_persistence_until_hours: regional.beats_persistence_until_hours,
      isPartialFallback: false,
    };
  }

  // Fallback for legacy saved verification.json files without by_region curves
  const leadHours: number[] = [];
  const model_rmse: number[] = [];
  const persistence_rmse: number[] = [];
  const climatology_rmse: number[] = [];
  const model_acc: number[] = [];
  const model_bias: number[] = [];
  const model_mae: number[] = [];

  for (const h of [...ver.headline_hours].sort((a, b) => a - b)) {
    const row = vr.by_lead[String(h)]?.regions.find((r) => r.region === region);
    if (!row) continue;
    leadHours.push(h);
    model_rmse.push(row.rmse);
    persistence_rmse.push(row.persistence_rmse);
    climatology_rmse.push(row.climatology_rmse);
    model_acc.push(row.acc);
    model_bias.push(row.bias);
    model_mae.push(row.mae);
  }

  return {
    leadHours,
    model_rmse,
    persistence_rmse,
    climatology_rmse,
    model_acc,
    persistence_acc: [],
    model_bias,
    model_mae,
    activity_ratio: null,
    acc_06_hours: null,
    beats_persistence_until_hours: null,
    isPartialFallback: true,
  };
}

export function alignLeadSeries(
  leadsA: number[],
  valsA: number[],
  leadsB: number[],
  valsB: number[]
): { leads: number[]; a: number[]; b: number[] } {
  const mapA = new Map<number, number>();
  for (let i = 0; i < leadsA.length && i < valsA.length; i++) {
    mapA.set(leadsA[i], valsA[i]);
  }
  const mapB = new Map<number, number>();
  for (let i = 0; i < leadsB.length && i < valsB.length; i++) {
    mapB.set(leadsB[i], valsB[i]);
  }
  const leads = Array.from(mapA.keys())
    .filter((h) => mapB.has(h))
    .sort((x, y) => x - y);
  return {
    leads,
    a: leads.map((h) => mapA.get(h)!),
    b: leads.map((h) => mapB.get(h)!),
  };
}

export function computeScoreDiff(
  valsA: number[],
  valsB: number[],
  relativePct = false
): number[] {
  const n = Math.min(valsA.length, valsB.length);
  const out: number[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const a = valsA[i];
    const b = valsB[i];
    out[i] = relativePct
      ? ((a - b) / Math.max(1e-9, Math.abs(b))) * 100
      : a - b;
  }
  return out;
}

export function computeSpectrumDiffDb(specA: number[], specB: number[]): number[] {
  const n = Math.min(specA.length, specB.length);
  const out: number[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const pa = Math.max(1e-12, specA[i]);
    const pb = Math.max(1e-12, specB[i]);
    out[i] = 10 * Math.log10(pa / pb);
  }
  return out;
}

export interface SpatialDiffResult {
  diffField: Float32Array;
  absMax: number;
  meanDiff: number;
}

export function computeSpatialDiffField(
  fieldA: number[],
  fieldB: number[],
  mode: 'signed' | 'abs_err'
): SpatialDiffResult | null {
  if (fieldA.length !== fieldB.length || fieldA.length === 0) {
    return null;
  }
  const n = fieldA.length;
  const diffField = new Float32Array(n);
  let absMax = 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const d =
      mode === 'abs_err'
        ? Math.abs(fieldA[i]) - Math.abs(fieldB[i])
        : fieldA[i] - fieldB[i];
    diffField[i] = d;
    sum += d;
    const ad = Math.abs(d);
    if (ad > absMax) absMax = ad;
  }
  return {
    diffField,
    absMax: Math.max(1e-6, absMax),
    meanDiff: sum / n,
  };
}
