import type {
  CaseRolloutResult,
  DataEstimate,
  DatasetConfig,
  DryRunResult,
  HealthInfo,
  LeadMetrics,
  LocalDataPack,
  LossConfig,
  LossDryRunResult,
  LossPresetItem,
  ModelIR,
  RealSampleField,
  SavedModelRecord,
  SavedRunMeta,
  TrainConfig,
  ValidationResult,
  VerificationReport,
} from '../types/modelIr';

export async function checkHealth(): Promise<HealthInfo> {
  try {
    const res = await fetch('/api/health');
    if (!res.ok) return { online: false };
    const data = await res.json();
    return {
      online: true,
      mode: data.mode,
      torch_available: Boolean(data.torch_available),
      xarray_available: Boolean(data.xarray_available),
      device: data.device,
      gpu_name: data.gpu_name ?? null,
      gpu_vram_total_gb: typeof data.gpu_vram_total_gb === 'number' ? data.gpu_vram_total_gb : null,
      gpu_vram_free_gb: typeof data.gpu_vram_free_gb === 'number' ? data.gpu_vram_free_gb : null,
      amp_dtype: data.amp_dtype,
    };
  } catch {
    return { online: false };
  }
}

export async function fetchPresets(): Promise<ModelIR[] | null> {
  try {
    const res = await fetch('/api/presets');
    if (!res.ok) return null;
    return (await res.json()) as ModelIR[];
  } catch {
    return null;
  }
}

export interface ValidateVramOptions {
  batchSize?: number;
  maxRolloutSteps?: number;
  vramBudgetGb?: number | null;
}

export async function validateGraphRemote(
  ir: ModelIR,
  dataset: DatasetConfig,
  vramOpts?: ValidateVramOptions
): Promise<ValidationResult | null> {
  try {
    const res = await fetch('/api/graph/validate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ir,
        dataset,
        ...(vramOpts?.batchSize ? { batch_size: vramOpts.batchSize } : {}),
        ...(vramOpts?.maxRolloutSteps ? { max_rollout_steps: vramOpts.maxRolloutSteps } : {}),
        ...(vramOpts?.vramBudgetGb != null && vramOpts.vramBudgetGb > 0
          ? { vram_budget_gb: vramOpts.vramBudgetGb }
          : {}),
      }),
    });
    if (!res.ok) return null;
    return (await res.json()) as ValidationResult;
  } catch {
    return null;
  }
}

export async function dryRunRemote(
  ir: ModelIR,
  dataset: DatasetConfig
): Promise<DryRunResult | null> {
  try {
    const res = await fetch('/api/graph/dry-run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ir, dataset }),
    });
    if (!res.ok) return null;
    return (await res.json()) as DryRunResult;
  } catch {
    return null;
  }
}

export async function codegenRemote(
  ir: ModelIR,
  dataset: DatasetConfig
): Promise<{ code: string; filename: string } | null> {
  try {
    const res = await fetch('/api/graph/codegen', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ir, dataset }),
    });
    if (!res.ok) return null;
    return (await res.json()) as { code: string; filename: string };
  } catch {
    return null;
  }
}

export async function estimateDataRemote(dataset: DatasetConfig): Promise<DataEstimate | null> {
  try {
    const res = await fetch('/api/data/estimate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(dataset),
    });
    if (!res.ok) return null;
    return (await res.json()) as DataEstimate;
  } catch {
    return null;
  }
}

export async function listDatasetsRemote(): Promise<LocalDataPack[]> {
  try {
    const res = await fetch('/api/data/datasets');
    if (!res.ok) return [];
    return (await res.json()) as LocalDataPack[];
  } catch {
    return [];
  }
}

export async function startRealFetchRemote(
  dataset: DatasetConfig,
  packName?: string
): Promise<{ job_id?: string; pack_id?: string; already_running?: boolean; error?: string } | null> {
  try {
    const res = await fetch('/api/data/fetch-real', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset, pack_name: packName }),
    });
    if (!res.ok) {
      try {
        const errData = await res.json();
        return { error: String(errData?.detail ?? `HTTP ${res.status}`) };
      } catch {
        return { error: `HTTP ${res.status}` };
      }
    }
    return await res.json();
  } catch {
    return null;
  }
}

export async function getActiveFetchJobsRemote(): Promise<
  Array<{
    job_id: string;
    pack_id?: string;
    status: 'running' | 'done' | 'error';
    pct: number;
    message: string;
    manifest?: LocalDataPack | null;
    error?: string | null;
  }>
> {
  try {
    const res = await fetch('/api/data/fetch-active');
    if (!res.ok) return [];
    return await res.json();
  } catch {
    return [];
  }
}

export async function getFetchStatusRemote(jobId: string): Promise<{
  job_id?: string;
  pack_id?: string;
  status: 'running' | 'done' | 'error';
  pct: number;
  message: string;
  manifest?: LocalDataPack | null;
  error?: string | null;
} | null> {
  try {
    const res = await fetch(`/api/data/fetch-status/${jobId}`);
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export async function fetchDatasetSampleRemote(
  packId: string,
  index: number,
  variable: string
): Promise<RealSampleField | null> {
  try {
    const res = await fetch(
      `/api/data/datasets/${encodeURIComponent(packId)}/sample?index=${index}&variable=${encodeURIComponent(variable)}`
    );
    if (!res.ok) return null;
    return (await res.json()) as RealSampleField;
  } catch {
    return null;
  }
}

export interface VariableCatalog {
  levels: number[];
  upper_families: Array<{
    prefix: string;
    wb2_name: string;
    unit: string;
    name: string;
    desc: string;
  }>;
  surface_vars: Array<{
    key: string;
    wb2_name: string;
    unit: string;
    name: string;
    desc: string;
  }>;
  zarr_upper?: Array<{ wb2_name: string; unit: string; long_name: string; has_level: boolean }>;
  zarr_surface?: Array<{ wb2_name: string; unit: string; long_name: string; has_level: boolean }>;
  probed?: boolean;
  probe_error?: string;
}

export async function fetchVariableCatalogRemote(probe = false): Promise<VariableCatalog | null> {
  try {
    const res = await fetch(`/api/data/catalog?probe=${probe ? 'true' : 'false'}`);
    if (!res.ok) return null;
    return (await res.json()) as VariableCatalog;
  } catch {
    return null;
  }
}

export async function getDataCacheRemote(
  resolution?: string
): Promise<import('../types/modelIr').CacheInventory | null> {
  try {
    const qs = resolution ? `?resolution=${encodeURIComponent(resolution)}` : '';
    const res = await fetch(`/api/data/cache${qs}`);
    if (!res.ok) return null;
    return (await res.json()) as import('../types/modelIr').CacheInventory;
  } catch {
    return null;
  }
}

export async function deleteDatasetPackRemote(packId: string): Promise<{ ok: boolean; error?: string }> {
  try {
    const res = await fetch(`/api/data/datasets/${encodeURIComponent(packId)}`, { method: 'DELETE' });
    if (!res.ok) {
      try {
        const d = await res.json();
        return { ok: false, error: String(d?.detail ?? `HTTP ${res.status}`) };
      } catch {
        return { ok: false, error: `HTTP ${res.status}` };
      }
    }
    return { ok: true };
  } catch {
    return { ok: false, error: 'サーバーに接続できませんでした。' };
  }
}

export async function clearDataCacheRemote(
  cacheId?: string,
  resolution?: string
): Promise<{ ok: boolean; error?: string }> {
  try {
    const params = new URLSearchParams();
    if (cacheId) params.set('cache_id', cacheId);
    if (resolution) params.set('resolution', resolution);
    const qs = params.toString() ? `?${params.toString()}` : '';
    const res = await fetch(`/api/data/cache${qs}`, { method: 'DELETE' });
    if (!res.ok) {
      try {
        const d = await res.json();
        return { ok: false, error: String(d?.detail ?? `HTTP ${res.status}`) };
      } catch {
        return { ok: false, error: `HTTP ${res.status}` };
      }
    }
    return { ok: true };
  } catch {
    return { ok: false, error: 'サーバーに接続できませんでした。' };
  }
}

export async function fetchDemoDataRemote(dataset: DatasetConfig): Promise<{ path?: string } | null> {
  try {
    const res = await fetch('/api/data/fetch-demo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset }),
    });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export interface TrainStreamEvent {
  type: 'start' | 'progress' | 'epoch' | 'status' | 'done' | 'error';
  mode?: 'real-pytorch' | 'sim';
  run_id?: string;
  device?: string;
  gpu_name?: string | null;
  amp_mode?: string;
  data_residency?: string;
  effective_batch_size?: number;
  epoch_sec?: number;
  samples_per_sec?: number;
  epoch?: number;
  total_epochs?: number;
  batch?: number;
  total_batches?: number;
  phase?: 'init' | 'train' | 'val' | 'quick_eval' | 'full_eval' | 'epoch_done' | 'done' | 'error' | string;
  batch_loss?: number;
  elapsed_sec?: number;
  rollout_steps?: number;
  progress?: number;
  stage?: string;
  train_loss?: number;
  val_loss?: number;
  train_loss_1step?: number;
  val_loss_1step?: number;
  lr?: number;
  lr_start?: number;
  rmse_72h?: number;
  acc_72h?: number;
  duration_sec?: number;
  message?: string;
  level?: 'info' | 'warn' | 'error';
  oom_notice?: string;
  metrics?: LeadMetrics;
  verification?: VerificationReport;
  profile?: {
    skill_factor: number;
    blur_factor: number;
    seam_penalty: number;
    unstable_post_ln: boolean;
    is_direct: boolean;
  };
}

export interface ActiveTrainingSnapshot {
  run_id: string;
  mode: 'real-pytorch';
  pack_id: string;
  model_name: string;
  device: string;
  gpu_name?: string | null;
  amp_mode?: string;
  data_residency?: string;
  effective_batch_size?: number;
  epoch_sec?: number;
  samples_per_sec?: number;
  current_lr?: number | null;
  epoch: number;
  total_epochs: number;
  batch?: number;
  total_batches?: number;
  phase?: string;
  batch_loss?: number | null;
  stage: string;
  status_message: string;
  status_level?: 'info' | 'warn' | 'error';
  oom_notice?: string;
  stop_requested: boolean;
  done: boolean;
  loss_history: Array<{
    epoch: number;
    rollout_steps?: number;
    train_loss: number;
    val_loss: number;
    train_loss_1step?: number;
    val_loss_1step?: number;
    lr?: number;
    lr_start?: number;
    stage: string;
    rmse_72h?: number;
    acc_72h?: number;
    epoch_sec?: number;
    samples_per_sec?: number;
  }>;
  metrics?: LeadMetrics | null;
  event_cursor: number;
}

export async function getActiveTrainingRemote(): Promise<ActiveTrainingSnapshot | null> {
  try {
    const res = await fetch('/api/train/active');
    if (!res.ok) return null;
    const data = (await res.json()) as { active?: boolean; job?: ActiveTrainingSnapshot | null };
    return data.active && data.job ? data.job : null;
  } catch {
    return null;
  }
}

export async function startTrainingRemote(
  ir: ModelIR,
  dataset: DatasetConfig,
  train: TrainConfig,
  packId?: string | null,
  mode: 'auto' | 'real' | 'sim' = 'auto'
): Promise<
  | { run_id: string; mode: string; device?: string; profile?: TrainStreamEvent['profile'] }
  | { conflict: true; error: string }
  | { conflict?: false; error: string }
  | null
> {
  try {
    const res = await fetch('/api/train/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ir, dataset, train, pack_id: packId ?? null, mode }),
    });
    if (res.status === 409) {
      const body = await res.json().catch(() => ({}));
      return {
        conflict: true,
        error: typeof body.detail === 'string' ? body.detail : '別の学習ジョブが実行中です。',
      };
    }
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      const msg =
        typeof body.detail === 'string'
          ? body.detail
          : Array.isArray(body.detail?.errors)
          ? body.detail.errors.join(' / ')
          : `学習開始に失敗しました (HTTP ${res.status})`;
      return { error: msg };
    }
    return await res.json();
  } catch {
    return null;
  }
}

export async function stopTrainingRemote(runId: string): Promise<void> {
  try {
    await fetch(`/api/train/stop/${encodeURIComponent(runId)}`, { method: 'POST' });
  } catch {
    // ignore
  }
}

export function subscribeTrainingSSE(
  runId: string,
  onEvent: (ev: TrainStreamEvent) => void,
  onError: () => void,
  after = 0
): () => void {
  const qs = after > 0 ? `?after=${encodeURIComponent(String(after))}` : '';
  const es = new EventSource(`/api/train/stream/${encodeURIComponent(runId)}${qs}`);
  es.onmessage = (msg) => {
    try {
      const data = JSON.parse(msg.data) as TrainStreamEvent;
      onEvent(data);
      if (data.type === 'done' || data.type === 'error') es.close();
    } catch {
      // ignore malformed chunk
    }
  };
  es.onerror = () => {
    es.close();
    onError();
  };
  return () => es.close();
}

export async function listVerifyRunsRemote(): Promise<SavedRunMeta[]> {
  try {
    const res = await fetch('/api/verify/runs');
    if (!res.ok) return [];
    return (await res.json()) as SavedRunMeta[];
  } catch {
    return [];
  }
}

export async function getVerifyRunRemote(
  runId: string
): Promise<{ meta: SavedRunMeta; verification: VerificationReport } | null> {
  try {
    const res = await fetch(`/api/verify/runs/${encodeURIComponent(runId)}`);
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export async function rerunVerifyRemote(
  runId: string,
  maxInits: number,
  maxLeadHours = 120
): Promise<{ run_id: string; verification: VerificationReport } | null> {
  try {
    const res = await fetch(`/api/verify/runs/${encodeURIComponent(runId)}/rerun`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ max_inits: maxInits, max_lead_hours: maxLeadHours }),
    });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export async function runVerifyCaseRemote(
  runId: string,
  initIdx: number,
  variable: string,
  maxLeadHours = 120,
  perturbations: Array<{ latDeg: number; lonDeg: number; ampMeters: number }> = [],
  initTime?: string
): Promise<CaseRolloutResult | null> {
  try {
    const res = await fetch(`/api/verify/runs/${encodeURIComponent(runId)}/case`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        init_idx: initIdx,
        init_time: initTime ?? null,
        variable,
        max_lead_hours: maxLeadHours,
        perturbations,
      }),
    });
    if (!res.ok) return null;
    return (await res.json()) as CaseRolloutResult;
  } catch {
    return null;
  }
}

export async function listSavedModelsRemote(): Promise<SavedModelRecord[]> {
  try {
    const res = await fetch('/api/models');
    if (!res.ok) return [];
    return (await res.json()) as SavedModelRecord[];
  } catch {
    return [];
  }
}

export async function saveModelRemote(
  ir: ModelIR,
  modelId?: string,
  folder?: string
): Promise<SavedModelRecord | null> {
  try {
    const res = await fetch('/api/models', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ir,
        model_id: modelId,
        ...(folder !== undefined ? { folder } : {}),
      }),
    });
    if (!res.ok) return null;
    return (await res.json()) as SavedModelRecord;
  } catch {
    return null;
  }
}

export async function patchModelRemote(
  modelId: string,
  patch: { folder?: string; name?: string; description?: string }
): Promise<SavedModelRecord | null> {
  try {
    const res = await fetch(`/api/models/${encodeURIComponent(modelId)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
    if (!res.ok) return null;
    return (await res.json()) as SavedModelRecord;
  } catch {
    return null;
  }
}

export async function deleteModelRemote(modelId: string): Promise<boolean> {
  try {
    const res = await fetch(`/api/models/${encodeURIComponent(modelId)}`, { method: 'DELETE' });
    return res.ok;
  } catch {
    return false;
  }
}

export async function listLossesRemote(): Promise<LossPresetItem[]> {
  try {
    const res = await fetch('/api/losses');
    if (!res.ok) return [];
    return (await res.json()) as LossPresetItem[];
  } catch {
    return [];
  }
}

export async function saveLossRemote(
  name: string,
  description: string,
  lossConfig: LossConfig,
  lossId?: string
): Promise<LossPresetItem | null> {
  try {
    const res = await fetch('/api/losses', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, description, loss_config: lossConfig, loss_id: lossId }),
    });
    if (!res.ok) return null;
    return (await res.json()) as LossPresetItem;
  } catch {
    return null;
  }
}

export async function deleteLossRemote(lossId: string): Promise<boolean> {
  try {
    const res = await fetch(`/api/losses/${encodeURIComponent(lossId)}`, { method: 'DELETE' });
    return res.ok;
  } catch {
    return false;
  }
}

export async function dryRunLossRemote(
  lossConfig: LossConfig,
  variables: string[],
  resolution?: string
): Promise<LossDryRunResult | null> {
  try {
    const res = await fetch('/api/losses/dry-run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        loss_config: lossConfig,
        variables,
        ...(resolution ? { resolution } : {}),
      }),
    });
    if (!res.ok) return null;
    return (await res.json()) as LossDryRunResult;
  } catch {
    return null;
  }
}

export async function patchVerifyRunRemote(
  runId: string,
  patch: string | { run_name?: string; run_note?: string; folder?: string }
): Promise<SavedRunMeta | null> {
  try {
    const payload = typeof patch === 'string' ? { run_note: patch } : patch;
    const res = await fetch(`/api/verify/runs/${encodeURIComponent(runId)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) return null;
    const data = await res.json();
    return data.meta as SavedRunMeta;
  } catch {
    return null;
  }
}

export async function deleteVerifyRunRemote(runId: string): Promise<boolean> {
  try {
    const res = await fetch(`/api/verify/runs/${encodeURIComponent(runId)}`, { method: 'DELETE' });
    return res.ok;
  } catch {
    return false;
  }
}
