export type SpatialDomain = 'Grid' | 'Tokens' | 'Mesh' | 'Spectral';
export type DiagnosticSeverity = 'ok' | 'info' | 'warn' | 'error';
export type GradHealth = 'ok' | 'warn' | 'error';

export interface NodeUI {
  x: number;
  y: number;
}

export interface NodeSpec {
  id: string;
  op: string;
  label?: string;
  params: Record<string, string | number | boolean>;
  ui: NodeUI;
}

export interface EdgeSpec {
  id: string;
  source: string;
  source_handle: string;
  target: string;
  target_handle: string;
}

export interface GraphSpec {
  domain?: SpatialDomain;
  nodes: NodeSpec[];
  edges: EdgeSpec[];
}

export interface ModelIR {
  schema_version: string;
  name: string;
  description: string;
  macro_graph: GraphSpec;
  subgraphs: Record<string, GraphSpec>;
}

export type StaticFeatureKey = 'orography' | 'land_sea_mask' | 'lat_sincos' | 'lon_sincos';
export type ForcingFeatureKey = 'doy_sincos' | 'hour_sincos' | 'toa_solar';

export interface FeatureOptionMeta<K extends string> {
  key: K;
  label: string;
  shortLabel: string;
  channels: number;
  desc: string;
}

export const STATIC_FEATURE_OPTIONS: FeatureOptionMeta<StaticFeatureKey>[] = [
  { key: 'orography', label: '地形高度 (Orography)', shortLabel: 'orog', channels: 1, desc: '山岳波・チベット高原・ロッキー山脈の強制' },
  { key: 'land_sea_mask', label: '海陸マスク (Land-Sea)', shortLabel: 'lsm', channels: 1, desc: '大陸と海洋の熱容量・摩擦差' },
  { key: 'lat_sincos', label: '緯度 sin/cos(lat)', shortLabel: 'lat', channels: 2, desc: 'コリオリ力・緯度帯の位置情報' },
  { key: 'lon_sincos', label: '経度 sin/cos(lon)', shortLabel: 'lon', channels: 2, desc: '循環経度座標（日付変更線連続）' },
];

export const FORCING_FEATURE_OPTIONS: FeatureOptionMeta<ForcingFeatureKey>[] = [
  { key: 'doy_sincos', label: '季節周期 sin/cos(DOY)', shortLabel: 'doy', channels: 2, desc: '季節変化（冬ジェット／夏高気圧）' },
  { key: 'hour_sincos', label: '日変化 sin/cos(UTC)', shortLabel: 'utc', channels: 2, desc: '時刻サイクル（日周変動）' },
  { key: 'toa_solar', label: '大気上端日射量 (TOA Solar)', shortLabel: 'toa', channels: 1, desc: '緯度×経度×日時から解析計算する太陽入射量（追加DL不要）' },
];

export type ResolutionKey = '64x32' | '128x64' | '240x121';

export interface ResolutionSpec {
  key: ResolutionKey;
  label: string;
  shortLabel: string;
  deg: number;
  latSize: number;
  lonSize: number;
  hasPoles: boolean;
  recommendedPatchSize: number;
  zarrUri: string;
  derivedFrom: ResolutionKey | null;
  note: string;
}

export const RESOLUTION_SPECS: Record<ResolutionKey, ResolutionSpec> = {
  '64x32': {
    key: '64x32',
    label: '64×32 (5.625°)',
    shortLabel: '64×32',
    deg: 5.625,
    latSize: 32,
    lonSize: 64,
    hasPoles: false,
    recommendedPatchSize: 2,
    zarrUri: 'gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr',
    derivedFrom: null,
    note: '超軽量・教育向け（最速。CPU / Colab で秒速学習）',
  },
  '128x64': {
    key: '128x64',
    label: '128×64 (2.8125°)',
    shortLabel: '128×64',
    deg: 2.8125,
    latSize: 64,
    lonSize: 128,
    hasPoles: false,
    recommendedPatchSize: 4,
    zarrUri: 'gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr',
    derivedFrom: '240x121',
    note: '中解像度バランス型（240×121 キャッシュからローカル再格子化可能）',
  },
  '240x121': {
    key: '240x121',
    label: '240×121 (1.5°)',
    shortLabel: '240×121',
    deg: 1.5,
    latSize: 121,
    lonSize: 240,
    hasPoles: true,
    recommendedPatchSize: 8,
    zarrUri: 'gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr',
    derivedFrom: null,
    note: 'WB2 1.5° 公式準拠（GPU 推奨・ViT は patch_size=8 推奨）',
  },
};

export const RESOLUTION_OPTIONS: ResolutionSpec[] = [
  RESOLUTION_SPECS['64x32'],
  RESOLUTION_SPECS['128x64'],
  RESOLUTION_SPECS['240x121'],
];

export function getResolutionSpec(res?: string | null): ResolutionSpec {
  if (!res) return RESOLUTION_SPECS['64x32'];
  const norm = res.trim().toLowerCase().replace('×', 'x').split(' ')[0] as ResolutionKey;
  return RESOLUTION_SPECS[norm] ?? RESOLUTION_SPECS['64x32'];
}

export interface DatasetConfig {
  variables: string[];
  resolution?: ResolutionKey;
  start_year: number;
  end_year: number;
  step_hours: 6 | 12 | 24;
  history_steps: 1 | 2;
  use_static: boolean;
  use_forcing: boolean;
  static_features?: StaticFeatureKey[] | null;
  forcing_features?: ForcingFeatureKey[] | null;
  train_end_year: number;
  val_year: number;
}

export function resolveStaticFeatures(ds: DatasetConfig): StaticFeatureKey[] {
  const feats = ds.static_features;
  if (Array.isArray(feats)) {
    return STATIC_FEATURE_OPTIONS.map((o) => o.key).filter((k) => feats.includes(k));
  }
  return ds.use_static ? STATIC_FEATURE_OPTIONS.map((o) => o.key) : [];
}

export function resolveForcingFeatures(ds: DatasetConfig): ForcingFeatureKey[] {
  const feats = ds.forcing_features;
  if (Array.isArray(feats)) {
    return FORCING_FEATURE_OPTIONS.map((o) => o.key).filter((k) => feats.includes(k));
  }
  return ds.use_forcing ? ['doy_sincos', 'hour_sincos'] : [];
}

export function countStaticChannels(ds: DatasetConfig): number {
  const active = resolveStaticFeatures(ds);
  return STATIC_FEATURE_OPTIONS.reduce((acc, o) => acc + (active.includes(o.key) ? o.channels : 0), 0);
}

export function countForcingChannels(ds: DatasetConfig): number {
  const active = resolveForcingFeatures(ds);
  return FORCING_FEATURE_OPTIONS.reduce((acc, o) => acc + (active.includes(o.key) ? o.channels : 0), 0);
}

export interface TensorShapeInfo {
  domain: SpatialDomain;
  dims: number[];
  label: string;
}

export interface DiagnosticHint {
  severity: DiagnosticSeverity;
  code: string;
  title: string;
  message: string;
  scope: string;
  node_id?: string | null;
}

export interface NodeDiagnostic {
  node_id: string;
  scope: string;
  op: string;
  out_shape?: TensorShapeInfo | null;
  params: number;
  grad_norm: number;
  grad_health: GradHealth;
  note: string;
}

export interface ValidationResult {
  valid: boolean;
  errors: string[];
  warnings: DiagnosticHint[];
  total_params: number;
  flops_per_sample: number;
  estimated_vram_gb: number;
  estimated_vram_batch_size?: number;
  estimated_rollout_vram_gb?: number;
  estimated_rollout_min_vram_gb?: number;
  estimated_max_rollout_steps?: number;
  vram_budget_gb?: number;
  vram_budget_detected?: boolean;
  estimated_t4_epoch_sec: number;
  ln_style: 'pre' | 'post' | 'mixed' | 'none';
  head_mode: string;
  pad_modes: string[];
  has_global_skip: boolean;
  macro_node_shapes: Record<string, Record<string, TensorShapeInfo>>;
  macro_edge_shapes: Record<string, TensorShapeInfo>;
  subgraph_node_shapes: Record<string, Record<string, Record<string, TensorShapeInfo>>>;
  subgraph_edge_shapes: Record<string, Record<string, TensorShapeInfo>>;
  node_diagnostics: NodeDiagnostic[];
  subgraph_params: Record<string, number>;
}

export interface DryRunResult {
  torch_verified: boolean;
  output_shape?: number[];
  actual_params?: number;
  has_nan?: boolean;
  module_grad_norms?: Record<string, number>;
  message?: string;
}

export interface HealthInfo {
  online: boolean;
  mode?: string;
  torch_available?: boolean;
  xarray_available?: boolean;
  device?: string;
  gpu_name?: string | null;
  gpu_vram_total_gb?: number | null;
  gpu_vram_free_gb?: number | null;
  amp_dtype?: string;
}

export interface DataEstimate {
  zarr_uri: string;
  resolution: string;
  grid_shape: [number, number];
  total_years: number;
  train_years: number;
  val_years: number;
  test_years: number;
  samples_total: number;
  samples_train: number;
  channels_prog: number;
  channels_static: number;
  channels_forcing: number;
  size_fp32_mb: number;
  size_fp16_mb: number;
  ram_estimated_gb: number;
  fits_colab_t4_ram: boolean;
  fits_local_16gb_ram: boolean;
  download_eta_sec: number;
  cache_total_var_years?: number;
  cache_hit_var_years?: number;
  cache_missing_var_years?: number;
  cache_missing_mb?: number;
  cache_all_ready?: boolean;
  cache_delta_eta_sec?: number;
  cache_pack_exists?: boolean;
  cache_missing_details?: Array<{
    variable: string;
    cache_id?: string;
    missing_years: number[];
    cached_years: number[];
    clim_cached: boolean;
  }>;
}

export interface CacheInventoryEntry {
  cache_id: string;
  canonical_key: string;
  wb2_name: string;
  level: number | null;
  unit: string;
  years: number[];
  has_clim: boolean;
  clim_source: string;
  size_mb: number;
  resolution?: ResolutionKey;
}

export interface CacheResolutionInventory {
  resolution: ResolutionKey;
  static_cached: boolean;
  entries: CacheInventoryEntry[];
  var_years_map: Record<string, number[]>;
  total_size_mb: number;
}

export interface CacheInventory {
  resolution?: ResolutionKey;
  static_cached: boolean;
  entries: CacheInventoryEntry[];
  var_years_map: Record<string, number[]>;
  total_size_mb: number;
  all_resolutions_total_mb?: number;
  by_resolution?: Record<string, CacheResolutionInventory>;
}

export interface LocalDataPack {
  pack_id: string;
  mode: string;
  storage?: string;
  resolution_key?: ResolutionKey;
  resolution?: string;
  grid_shape?: [number, number];
  cache_stats?: {
    reused_var_years: number;
    downloaded_var_years: number;
    downloaded_mb: number;
  };
  disk_mb?: number;
  variables: string[];
  units?: string[];
  n_times?: number;
  time_start?: string;
  time_end?: string;
  size_mb?: number;
  has_arrays?: boolean;
  split_counts?: { train: number; val: number; test: number };
  config: DatasetConfig;
  created_at?: string;
}

export interface RealSampleField {
  pack_id: string;
  index: number;
  n_times: number;
  timestamp: string;
  variable: string;
  unit: string;
  lat_size: number;
  lon_size: number;
  min: number;
  max: number;
  field: number[];
}

export interface LeadMetrics {
  lead_hours: number[];
  model_rmse: number[];
  persistence_rmse: number[];
  climatology_rmse: number[];
  model_acc: number[];
  persistence_acc: number[];
  wavenumbers: number[];
  truth_spectrum: number[];
  pred_spectrum: number[];
  seam_penalty: number;
  blur_factor: number;
}

export interface LossConfig {
  mode: 'composite' | 'custom';
  mse_weight: number;
  mae_weight: number;
  huber_weight: number;
  huber_delta: number;
  charbonnier_weight: number;
  charbonnier_eps: number;
  spectral_weight: number;
  spectral_band: 'all' | 'synoptic' | 'high';
  gradient_weight: number;
  activity_weight: number;
  use_lat_weight: boolean;
  variable_weights: Record<string, number>;
  rollout_weight_mode: 'uniform' | 'decay' | 'final_focus' | 'custom';
  rollout_step_weights?: number[];
  custom_name: string;
  custom_code: string;
}

export const DEFAULT_CUSTOM_LOSS_CODE = `def custom_loss(pred, target, ctx):
    """Custom PyTorch Loss for AtmosToy Studio.
    pred, target: Tensor [B, K, H, W, C]
    ctx: lat_w, var_w, step_w, lats_deg, lons_deg, variables,
         zonal_grad(x), meridional_grad(x), zonal_fft_abs(x)
    """
    w = ctx["lat_w"] * ctx["var_w"] * ctx["step_w"]
    huber = F.huber_loss(pred, target, reduction="none", delta=0.75)
    spatial = (huber * w).mean()

    gx_p, gx_t = ctx["zonal_grad"](pred), ctx["zonal_grad"](target)
    gy_p, gy_t = ctx["meridional_grad"](pred), ctx["meridional_grad"](target)
    grad_loss = ((gx_p - gx_t).pow(2) * w).mean() + (gy_p - gy_t).pow(2).mean()

    spec_p, spec_t = ctx["zonal_fft_abs"](pred), ctx["zonal_fft_abs"](target)
    spec_loss = ((spec_p - spec_t).pow(2) * ctx["lat_w"]).mean()
    return spatial + 0.12 * spec_loss + 0.15 * grad_loss
`;

export const DEFAULT_LOSS_CONFIG: LossConfig = {
  mode: 'composite',
  mse_weight: 1.0,
  mae_weight: 0.0,
  huber_weight: 0.0,
  huber_delta: 1.0,
  charbonnier_weight: 0.0,
  charbonnier_eps: 0.001,
  spectral_weight: 0.0,
  spectral_band: 'synoptic',
  gradient_weight: 0.0,
  activity_weight: 0.0,
  use_lat_weight: true,
  variable_weights: {},
  rollout_weight_mode: 'uniform',
  rollout_step_weights: [1.0, 1.0, 1.0, 1.0],
  custom_name: '',
  custom_code: DEFAULT_CUSTOM_LOSS_CODE,
};

export function summarizeLossConfig(cfg?: LossConfig | null, fallbackType?: string): string {
  if (!cfg) return fallbackType || 'mse';
  if (cfg.mode === 'custom') return `Custom(${cfg.custom_name || 'PyTorch'})`;
  const terms: string[] = [];
  if (cfg.mse_weight > 0) terms.push(`${cfg.mse_weight}*MSE`);
  if (cfg.mae_weight > 0) terms.push(`${cfg.mae_weight}*MAE`);
  if (cfg.huber_weight > 0) terms.push(`${cfg.huber_weight}*Huber(δ=${cfg.huber_delta})`);
  if (cfg.charbonnier_weight > 0) terms.push(`${cfg.charbonnier_weight}*Charb`);
  if (cfg.spectral_weight > 0) terms.push(`${cfg.spectral_weight}*Spec[${cfg.spectral_band}]`);
  if (cfg.gradient_weight > 0) terms.push(`${cfg.gradient_weight}*Grad`);
  if (cfg.activity_weight > 0) terms.push(`${cfg.activity_weight}*Act`);
  if (terms.length === 0) terms.push('MSE(fallback)');
  const flags: string[] = [];
  if (!cfg.use_lat_weight) flags.push('no-latW');
  if (cfg.rollout_weight_mode === 'custom' && cfg.rollout_step_weights && cfg.rollout_step_weights.length > 0) {
    flags.push(`roll=[${cfg.rollout_step_weights.slice(0, 8).map((v) => Number(v.toFixed(2))).join(',')}]`);
  } else if (cfg.rollout_weight_mode !== 'uniform') {
    flags.push(`roll=${cfg.rollout_weight_mode}`);
  }
  return terms.join(' + ') + (flags.length ? ` (${flags.join(', ')})` : '');
}

export interface LossPresetItem {
  id: string;
  name: string;
  description: string;
  builtin: boolean;
  updated_at?: string;
  loss_config: LossConfig;
}

export interface LossDryRunResult {
  ok: boolean;
  summary?: string;
  sample_loss?: number;
  grad_norm?: number;
  message?: string;
  error?: string;
}

export interface SavedModelRecord {
  id: string;
  folder?: string;
  updated_at?: string;
  ir: ModelIR;
}

export interface RolloutStage {
  steps: number;
  epochs: number;
  lr_scale?: number;
}

export type LRScheduleType = 'cosine' | 'constant' | 'plateau';
export type LRStageDecayMode = 'global' | 'per_stage';

export interface LRScheduleConfig {
  type: LRScheduleType;
  min_lr_ratio: number;
  warmup_epochs: number;
  stage_decay_mode: LRStageDecayMode;
  use_stage_lr_scales: boolean;
  plateau_factor: number;
  plateau_patience: number;
}

export const DEFAULT_LR_SCHEDULE_CONFIG: LRScheduleConfig = {
  type: 'cosine',
  min_lr_ratio: 0.05,
  warmup_epochs: 0,
  stage_decay_mode: 'global',
  use_stage_lr_scales: false,
  plateau_factor: 0.5,
  plateau_patience: 2,
};

export interface TrainConfig {
  epochs: number;
  batch_size: number;
  learning_rate: number;
  lr_schedule?: LRScheduleConfig;
  weight_decay?: number;
  grad_clip?: number;
  loss_type: 'mse' | 'huber' | 'mse_spectral' | 'mae' | 'composite' | 'custom';
  loss_config?: LossConfig;
  rollout_curriculum: boolean;
  rollout_schedule?: RolloutStage[];
  seed: number;
  device: 'auto' | 'cuda' | 'mps' | 'cpu';
  max_batches_per_epoch: number;
  eval_inits: number;
  run_name?: string;
  run_note?: string;
  folder?: string;
}

export function defaultRolloutSchedule(totalEpochs = 12): RolloutStage[] {
  const n = Math.max(1, Math.min(200, Math.round(totalEpochs)));
  if (n < 4) return [{ steps: 1, epochs: n }];
  const e1 = Math.max(1, Math.floor(n * 0.55));
  const e2 = Math.max(1, Math.floor(n * 0.82) - e1);
  const e3 = Math.max(1, n - e1 - e2);
  return [
    { steps: 1, epochs: e1, lr_scale: 1.0 },
    { steps: 2, epochs: e2, lr_scale: 0.5 },
    { steps: 4, epochs: e3, lr_scale: 0.25 },
  ];
}

export function formatRolloutSchedule(tc?: TrainConfig | null): string {
  if (!tc) return '—';
  if (!tc.rollout_curriculum) return `1step×${tc.epochs}`;
  if (tc.rollout_schedule && tc.rollout_schedule.length > 0) {
    const showScales =
      Boolean(tc.lr_schedule?.use_stage_lr_scales) &&
      tc.rollout_schedule.some((s) => s.lr_scale !== undefined && Math.abs(s.lr_scale - 1) > 1e-6);
    return tc.rollout_schedule
      .map((s) => {
        const base = `${s.steps}step×${s.epochs}`;
        if (!showScales) return base;
        const sc = Number((s.lr_scale ?? 1).toPrecision(3));
        return `${base}(${sc}×)`;
      })
      .join(' → ');
  }
  return '1→2→4';
}

export function buildLossStageMarkers(
  points: Array<{ epoch: number; stage?: string; rollout_steps?: number }>
): Array<{ x: number; label: string; color?: string }> {
  const markers: Array<{ x: number; label: string; color?: string }> = [];
  for (let i = 1; i < points.length; i++) {
    const prev = points[i - 1];
    const cur = points[i];
    const prevK = prev.rollout_steps;
    const curK = cur.rollout_steps;
    const changed =
      prevK !== undefined && curK !== undefined
        ? prevK !== curK
        : Boolean(cur.stage && prev.stage && cur.stage !== prev.stage);
    if (changed) {
      const shortLbl =
        curK !== undefined
          ? `${curK}-step`
          : (cur.stage ?? '').split(' ')[0] || 'stage';
      markers.push({ x: cur.epoch, label: `→ ${shortLbl}`, color: '#7c3aed' });
    }
  }
  return markers;
}

export interface LossPoint {
  epoch: number;
  rollout_steps?: number;
  train: number;
  val: number;
  train1Step?: number;
  val1Step?: number;
  stage: string;
  lr?: number;
  lrStart?: number;
  rmse72: number;
  acc72: number;
  epoch_sec?: number;
  samples_per_sec?: number;
}

export interface SavedRunSnapshot {
  label: string;
  modelName: string;
  params: number;
  lnStyle: string;
  padModes: string[];
  headMode: string;
  variables: string[];
  lossType: string;
  metrics: LeadMetrics;
}

export interface RegionRow {
  region: string;
  label: string;
  rmse: number;
  persistence_rmse: number;
  climatology_rmse: number;
  acc: number;
  bias: number;
  mae: number;
}

export interface VerificationLeadBlock {
  lead_hour: number;
  spatial_rmse: number[];
  spatial_rmse_max: number;
  spatial_bias: number[];
  spatial_bias_absmax: number;
  truth_spectrum: number[];
  pred_spectrum: number[];
  regions: RegionRow[];
}

export type RegionKey = 'global' | 'nh_extratropics' | 'tropics' | 'sh_extratropics' | 'east_asia';

export const REGION_OPTIONS: Array<{ key: RegionKey; label: string; shortLabel: string }> = [
  { key: 'global', label: '全球 (Global)', shortLabel: '全球' },
  { key: 'nh_extratropics', label: '北半球中高緯度 (20–90°N)', shortLabel: '北半球' },
  { key: 'tropics', label: '熱帯 (20°S–20°N)', shortLabel: '熱帯' },
  { key: 'sh_extratropics', label: '南半球中高緯度 (20–90°S)', shortLabel: '南半球' },
  { key: 'east_asia', label: '東アジア・日本周辺', shortLabel: '東アジア' },
];

export interface RegionalCurveReport {
  region: string;
  label: string;
  model_rmse: number[];
  persistence_rmse: number[];
  climatology_rmse: number[];
  model_acc: number[];
  persistence_acc: number[];
  model_bias: number[];
  model_mae: number[];
  activity_ratio: number[];
  acc_06_hours: number | null;
  beats_persistence_until_hours: number;
}

export interface VerificationVarReport {
  variable: string;
  unit: string;
  model_rmse: number[];
  persistence_rmse: number[];
  climatology_rmse: number[];
  model_acc: number[];
  persistence_acc: number[];
  model_bias: number[];
  model_mae: number[];
  activity_ratio: number[];
  acc_06_hours: number | null;
  beats_persistence_until_hours: number;
  by_lead: Record<string, VerificationLeadBlock>;
  by_region?: Record<string, RegionalCurveReport>;
}

export interface VerificationCaseSummary {
  init_idx: number;
  init_time: string;
  rmse_ref: number;
  acc_ref: number;
  tag: '' | 'best' | 'median' | 'worst';
}

export interface VerificationReport {
  mode: string;
  pack_id: string;
  resolution?: ResolutionKey;
  grid_shape?: [number, number];
  n_inits: number;
  step_hours: number;
  lead_hours: number[];
  headline_hours: number[];
  wavenumbers: number[];
  variables: string[];
  primary_variable: string;
  per_variable: Record<string, VerificationVarReport>;
  cases: VerificationCaseSummary[];
}

export interface RunLossHistoryItem {
  epoch: number;
  rollout_steps?: number;
  stage: string;
  train_loss: number;
  val_loss: number;
  train_loss_1step?: number;
  val_loss_1step?: number;
  lr?: number;
  lr_start?: number;
  rmse_72h?: number | null;
  acc_72h?: number | null;
}

export interface SavedRunMeta {
  run_id: string;
  run_name?: string;
  run_note?: string;
  folder?: string;
  mode: string;
  pack_id: string;
  model_name: string;
  model_description?: string;
  device: string;
  total_params: number;
  ln_style: string;
  head_mode: string;
  pad_modes: string[];
  variables: string[];
  loss_summary?: string;
  lr_summary?: string;
  train_config: TrainConfig;
  dataset_config?: DatasetConfig;
  ir?: ModelIR;
  loss_history?: RunLossHistoryItem[];
  duration_sec: number;
  created_at: string;
  headline: {
    variable: string;
    unit: string;
    rmse_72h: number;
    persistence_rmse_72h: number;
    acc_72h: number;
    acc_06_hours: number | null;
    activity_72h: number;
  };
}

export interface CaseRolloutResult {
  run_id: string;
  resolution?: ResolutionKey;
  lat_size?: number;
  lon_size?: number;
  init_idx: number;
  init_time: string;
  variable: string;
  unit: string;
  lead_hours: number[];
  truth: number[][];
  control: number[][];
  perturbed: number[][] | null;
}

export type WeatherMapPalette = 'geopotential' | 'thermal' | 'diverging' | 'wind';

export interface WeatherVariableMeta {
  key: string;
  name: string;
  unit: string;
  desc: string;
  min: number;
  max: number;
  palette?: WeatherMapPalette;
  contourStep?: number;
  autoScale?: boolean;
}

export const WEATHER_VARS: WeatherVariableMeta[] = [
  { key: 'Z500', name: '500hPa ジオポテンシャル高度', unit: 'm', desc: '中層の流れ・ロスビー波（基本変数）', min: 4920, max: 5940, palette: 'geopotential', contourStep: 120 },
  { key: 'T850', name: '850hPa 気温', unit: 'K', desc: '傾圧性・前線帯（低気圧発達に効く）', min: 248, max: 302, palette: 'thermal', contourStep: 8 },
  { key: 'U500', name: '500hPa 東西風', unit: 'm/s', desc: '偏西風ジェットの移流速度', min: -25, max: 55, palette: 'wind', contourStep: 12 },
  { key: 'V500', name: '500hPa 南北風', unit: 'm/s', desc: 'トラフ/リッジの蛇行と渦輸送', min: -35, max: 35, palette: 'diverging', contourStep: 10 },
  { key: 'MSLP', name: '海面更正気圧', unit: 'hPa', desc: '地上の高気圧・低気圧中心', min: 970, max: 1042, palette: 'geopotential', contourStep: 8 },
];

export const WB2_PRESSURE_LEVELS: number[] = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000];

export const WB2_UPPER_FAMILIES: Array<{
  prefix: string;
  wb2_name: string;
  unit: string;
  name: string;
  desc: string;
  palette: WeatherMapPalette;
}> = [
  { prefix: 'Z', wb2_name: 'geopotential', unit: 'm', name: 'ジオポテンシャル高度', desc: '気圧面高度（トラフ・リッジ・大規模循環）', palette: 'geopotential' },
  { prefix: 'T', wb2_name: 'temperature', unit: 'K', name: '気温', desc: '温度場・傾圧性・前線構造', palette: 'thermal' },
  { prefix: 'U', wb2_name: 'u_component_of_wind', unit: 'm/s', name: '東西風 (U)', desc: 'ジェット気流・偏西風・貿易風', palette: 'wind' },
  { prefix: 'V', wb2_name: 'v_component_of_wind', unit: 'm/s', name: '南北風 (V)', desc: 'トラフ/リッジの蛇行・南北熱輸送', palette: 'diverging' },
  { prefix: 'Q', wb2_name: 'specific_humidity', unit: 'g/kg', name: '比湿', desc: '水蒸気量・大気の川・湿潤過程', palette: 'geopotential' },
  { prefix: 'W', wb2_name: 'vertical_velocity', unit: 'Pa/s', name: '鉛直p速度 (ω)', desc: '上昇流（負）・下降流（正）', palette: 'diverging' },
  { prefix: 'WS', wb2_name: 'wind_speed', unit: 'm/s', name: '風速', desc: '水平風速の大きさ √(U²+V²)', palette: 'wind' },
];

export const WB2_SURFACE_VARS: Array<{
  key: string;
  wb2_name: string;
  unit: string;
  name: string;
  desc: string;
  min: number;
  max: number;
  palette: WeatherMapPalette;
}> = [
  { key: 'MSLP', wb2_name: 'mean_sea_level_pressure', unit: 'hPa', name: '海面更正気圧', desc: '地上の高気圧・低気圧中心', min: 970, max: 1042, palette: 'geopotential' },
  { key: 'T2M', wb2_name: '2m_temperature', unit: 'K', name: '地上2m気温', desc: '地表面付近の気温（日射・季節変化が強い）', min: 235, max: 315, palette: 'thermal' },
  { key: 'U10', wb2_name: '10m_u_component_of_wind', unit: 'm/s', name: '地上10m東西風', desc: '地表面付近の東西風成分', min: -20, max: 20, palette: 'wind' },
  { key: 'V10', wb2_name: '10m_v_component_of_wind', unit: 'm/s', name: '地上10m南北風', desc: '地表面付近の南北風成分', min: -20, max: 20, palette: 'diverging' },
  { key: 'WS10', wb2_name: '10m_wind_speed', unit: 'm/s', name: '地上10m風速', desc: '地上10m水平風速', min: 0, max: 25, palette: 'wind' },
  { key: 'TP6H', wb2_name: 'total_precipitation_6hr', unit: 'mm/6h', name: '6時間積算降水量', desc: '間欠的な降水場（Loss設計の実験に最適）', min: 0, max: 20, palette: 'geopotential' },
  { key: 'SP', wb2_name: 'surface_pressure', unit: 'hPa', name: '地表面気圧', desc: '地形の影響を直接受ける地上気圧', min: 550, max: 1040, palette: 'geopotential' },
  { key: 'TCWV', wb2_name: 'total_column_water_vapour', unit: 'kg/m²', name: '可降水量 (TCWV)', desc: '大気柱全体の水蒸気総量', min: 0, max: 70, palette: 'geopotential' },
  { key: 'TCC', wb2_name: 'total_cloud_cover', unit: '0-1', name: '全雲量', desc: '格子内の雲被覆率 (0〜1)', min: 0, max: 1, palette: 'geopotential' },
  { key: 'SST', wb2_name: 'sea_surface_temperature', unit: 'K', name: '海面水温 (SST)', desc: '海面温度（陸地は海洋平均で補完）', min: 270, max: 306, palette: 'thermal' },
  { key: 'TISR', wb2_name: 'toa_incident_solar_radiation_6hr', unit: 'MJ/m²', name: '上端6h日射量', desc: '大気上端への6時間積算入射太陽放射', min: 0, max: 32, palette: 'thermal' },
];

export function getWeatherVarMeta(key: string): WeatherVariableMeta {
  const exact = WEATHER_VARS.find((v) => v.key === key);
  if (exact) return exact;

  const upper = key.trim().toUpperCase();
  const sfc = WB2_SURFACE_VARS.find((v) => v.key === upper);
  if (sfc) {
    return {
      key: sfc.key,
      name: sfc.name,
      unit: sfc.unit,
      desc: sfc.desc,
      min: sfc.min,
      max: sfc.max,
      palette: sfc.palette,
      autoScale: true,
    };
  }

  const mUp = /^(WS|Z|T|U|V|Q|W)(\d{2,4})$/.exec(upper);
  if (mUp) {
    const prefix = mUp[1];
    const lvl = Number(mUp[2]);
    const fam = WB2_UPPER_FAMILIES.find((f) => f.prefix === prefix);
    if (fam) {
      let min = 0;
      let max = 10;
      if (prefix === 'Z') {
        const baseZ = 44330 * (1 - Math.pow(lvl / 1013.25, 0.1903));
        const half = Math.max(250, 520 * Math.pow(500 / Math.max(lvl, 60), 0.35));
        min = Math.round(baseZ - half);
        max = Math.round(baseZ + half);
      } else if (prefix === 'T') {
        const baseT = 270 + (lvl - 850) * 0.08;
        min = Math.round(baseT - 28);
        max = Math.round(baseT + 28);
      } else if (prefix === 'U') {
        min = -30;
        max = lvl <= 350 ? 85 : 55;
      } else if (prefix === 'V') {
        min = lvl <= 350 ? -50 : -35;
        max = lvl <= 350 ? 50 : 35;
      } else if (prefix === 'WS') {
        min = 0;
        max = lvl <= 350 ? 85 : 55;
      } else if (prefix === 'Q') {
        min = 0;
        max = lvl >= 800 ? 20 : lvl >= 500 ? 10 : 2;
      } else if (prefix === 'W') {
        min = -0.8;
        max = 0.8;
      }
      return {
        key: `${prefix}${lvl}`,
        name: `${lvl}hPa ${fam.name}`,
        unit: fam.unit,
        desc: fam.desc,
        min,
        max,
        palette: fam.palette,
        autoScale: true,
      };
    }
  }

  const lower = key.toLowerCase();
  const palette: WeatherMapPalette = lower.includes('temp')
    ? 'thermal'
    : lower.includes('wind') || lower.includes('velocity')
      ? 'wind'
      : 'geopotential';
  return {
    key,
    name: key,
    unit: 'raw',
    desc: 'カスタム WeatherBench 2 Zarr 変数',
    min: -1,
    max: 1,
    palette,
    autoScale: true,
  };
}

export function computeFieldBounds(
  field: Float32Array | number[],
  fallbackMin: number,
  fallbackMax: number,
  symmetric = false
): { vmin: number; vmax: number; contourStep?: number } {
  let fmin = Infinity;
  let fmax = -Infinity;
  for (let i = 0; i < field.length; i++) {
    const v = field[i];
    if (Number.isFinite(v)) {
      if (v < fmin) fmin = v;
      if (v > fmax) fmax = v;
    }
  }
  if (!Number.isFinite(fmin) || !Number.isFinite(fmax)) {
    return { vmin: fallbackMin, vmax: fallbackMax };
  }
  if (symmetric) {
    const absMax = Math.max(Math.abs(fmin), Math.abs(fmax));
    const safe = absMax > 1e-6 ? absMax : 1;
    return { vmin: -safe, vmax: safe };
  }
  const span = fmax - fmin;
  if (span < 1e-6) {
    const pad = Math.abs(fmin) > 1 ? Math.abs(fmin) * 0.05 : 0.5;
    return { vmin: fmin - pad, vmax: fmax + pad };
  }
  const rawStep = span / 8;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const niceStep = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  return { vmin: fmin, vmax: fmax, contourStep: niceStep };
}

export const WB2_ZARR_URI =
  'gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr';
