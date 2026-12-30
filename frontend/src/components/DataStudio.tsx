import { useEffect, useMemo, useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CloudDownload,
  Database,
  Info,
  Plus,
  RefreshCw,
  ShieldCheck,
  Trash2,
  X,
} from 'lucide-react';
import { fetchDatasetSampleRemote, fetchVariableCatalogRemote, type VariableCatalog } from '../api/client';
import { generateTruthField } from '../engine/weatherSim';
import {
  computeFieldBounds,
  countForcingChannels,
  countStaticChannels,
  FORCING_FEATURE_OPTIONS,
  getResolutionSpec,
  getWeatherVarMeta,
  RESOLUTION_OPTIONS,
  resolveForcingFeatures,
  resolveStaticFeatures,
  STATIC_FEATURE_OPTIONS,
  WB2_PRESSURE_LEVELS,
  WB2_SURFACE_VARS,
  WB2_UPPER_FAMILIES,
  WEATHER_VARS,
  type CacheInventory,
  type DataEstimate,
  type DatasetConfig,
  type ForcingFeatureKey,
  type HealthInfo,
  type LocalDataPack,
  type RealSampleField,
  type ResolutionKey,
  type StaticFeatureKey,
} from '../types/modelIr';
import { HelpTip, TermTip } from './HelpTip';
import { WeatherMapCanvas } from './WeatherMapCanvas';

export interface FetchJobState {
  status: 'idle' | 'fetching' | 'done' | 'error';
  pct: number;
  message: string;
  jobId?: string | null;
  packId?: string | null;
}

interface DataStudioProps {
  dataset: DatasetConfig;
  onChange: (next: DatasetConfig) => void;
  estimate: DataEstimate | null;
  health: HealthInfo;
  localPacks: LocalDataPack[];
  cacheInventory?: CacheInventory | null;
  activePackId: string | null;
  onSelectPack: (packId: string | null) => void;
  onDeletePack?: (packId: string) => Promise<{ ok: boolean; error?: string }>;
  fetchJob: FetchJobState;
  onStartFetch: () => void;
}

const STARTER_PACKS: Array<{
  id: string;
  title: string;
  desc: string;
  badge: string;
  cfg: Partial<DatasetConfig>;
}> = [
  {
    id: 'std-5var',
    title: '主要5変数 標準 (2015–2020)',
    desc: '推奨デフォルト・移流と傾圧発達を再現し全4モデルで高精度',
    badge: '~340 MB',
    cfg: { variables: ['Z500', 'T850', 'U500', 'V500', 'MSLP'], start_year: 2015, end_year: 2020, step_hours: 6, history_steps: 2, train_end_year: 2018, val_year: 2019 },
  },
  {
    id: 'starter-z500-4y',
    title: 'Z500 軽量 (2015–2020)',
    desc: '単一変数4年学習・短時間DLで試せる軽量パック',
    badge: '~75 MB',
    cfg: { variables: ['Z500'], start_year: 2015, end_year: 2020, step_hours: 6, history_steps: 2, train_end_year: 2018, val_year: 2019 },
  },
  {
    id: 'std-5var-10y',
    title: '主要5変数 長期 (2010–2020)',
    desc: '8年学習・さらに高精度な比較実験向け（GPU推奨）',
    badge: '~620 MB',
    cfg: { variables: ['Z500', 'T850', 'U500', 'V500', 'MSLP'], start_year: 2010, end_year: 2020, step_hours: 6, history_steps: 2, train_end_year: 2017, val_year: 2018 },
  },
  {
    id: 'long-z500',
    title: 'Z500 長期 (1980–2020)',
    desc: '多様な冬期・ブロッキング事例（GPU推奨）',
    badge: '~450 MB',
    cfg: { variables: ['Z500'], start_year: 1980, end_year: 2020, step_hours: 6, history_steps: 2, train_end_year: 2017, val_year: 2018 },
  },
];

function localEstimate(cfg: DatasetConfig): DataEstimate {
  const resSpec = getResolutionSpec(cfg.resolution);
  const totalYears = Math.max(1, cfg.end_year - cfg.start_year + 1);
  const trainEnd = Math.min(Math.max(cfg.start_year, cfg.train_end_year), cfg.end_year);
  const valYear = Math.min(Math.max(trainEnd + 1 <= cfg.end_year ? trainEnd + 1 : trainEnd, cfg.val_year), cfg.end_year);
  const trainYears = Math.max(1, trainEnd - cfg.start_year + 1);
  const valYears = valYear > trainEnd && valYear <= cfg.end_year ? 1 : 0;
  const testYears = Math.max(0, cfg.end_year - valYear);
  const stepsPerYear = 365 * (24 / cfg.step_hours);
  const samplesTotal = totalYears * stepsPerYear;
  const cProg = Math.max(1, cfg.variables.length);
  const sizeFp32 = Number(((samplesTotal * resSpec.latSize * resSpec.lonSize * cProg * 4) / 1024 ** 2).toFixed(1));
  const ramGb = Number(((sizeFp32 * 1.35) / 1024 + 1.2).toFixed(2));
  return {
    zarr_uri: resSpec.zarrUri,
    resolution: resSpec.label,
    grid_shape: [resSpec.latSize, resSpec.lonSize],
    total_years: totalYears,
    train_years: trainYears,
    val_years: valYears,
    test_years: testYears,
    samples_total: samplesTotal,
    samples_train: trainYears * stepsPerYear,
    channels_prog: cProg,
    channels_static: countStaticChannels(cfg),
    channels_forcing: countForcingChannels(cfg),
    size_fp32_mb: sizeFp32,
    size_fp16_mb: Number((sizeFp32 * 0.5).toFixed(1)),
    ram_estimated_gb: ramGb,
    fits_colab_t4_ram: ramGb <= 11.5,
    fits_local_16gb_ram: ramGb <= 14.5,
    download_eta_sec: Math.max(6, Math.round(sizeFp32 * 0.085)),
  };
}

export function DataStudio({
  dataset,
  onChange,
  estimate,
  health,
  localPacks,
  cacheInventory,
  activePackId,
  onSelectPack,
  onDeletePack,
  fetchJob,
  onStartFetch,
}: DataStudioProps) {
  const [previewVar, setPreviewVar] = useState<string>(dataset.variables[0] ?? 'Z500');
  const [previewStep, setPreviewStep] = useState<number>(0);
  const [realSample, setRealSample] = useState<RealSampleField | null>(null);
  const [pickerOpen, setPickerOpen] = useState<boolean>(false);
  const [pickerTab, setPickerTab] = useState<'upper' | 'surface' | 'raw'>('upper');
  const [selectedFamily, setSelectedFamily] = useState<string>('Z');
  const [rawInput, setRawInput] = useState<string>('');
  const [rawError, setRawError] = useState<string | null>(null);
  const [probeCatalog, setProbeCatalog] = useState<VariableCatalog | null>(null);
  const [probing, setProbing] = useState<boolean>(false);
  const [cacheOpen, setCacheOpen] = useState<boolean>(false);
  const [armedDeletePack, setArmedDeletePack] = useState<string | null>(null);
  const [packDeleteError, setPackDeleteError] = useState<string | null>(null);

  const activeRes = getResolutionSpec(dataset.resolution);
  const activeResCache = cacheInventory?.by_resolution?.[activeRes.key] ?? cacheInventory;
  const parentResCache = activeRes.derivedFrom
    ? cacheInventory?.by_resolution?.[activeRes.derivedFrom]
    : undefined;

  const defaultVarKeys = useMemo(() => new Set(WEATHER_VARS.map((v) => v.key)), []);
  const customVars = useMemo(
    () => dataset.variables.filter((v) => !defaultVarKeys.has(v)),
    [dataset.variables, defaultVarKeys]
  );

  const formatYearRanges = (years: number[]): string => {
    if (years.length === 0) return 'なし';
    const sorted = [...new Set(years)].sort((a, b) => a - b);
    const spans: string[] = [];
    let start = sorted[0];
    let prev = sorted[0];
    for (let i = 1; i < sorted.length; i++) {
      if (sorted[i] === prev + 1) {
        prev = sorted[i];
      } else {
        spans.push(start === prev ? `${start}` : `${start}–${prev}`);
        start = prev = sorted[i];
      }
    }
    spans.push(start === prev ? `${start}` : `${start}–${prev}`);
    return spans.join(', ');
  };

  const getVarCacheInfo = (key: string): { status: 'full' | 'partial' | 'none'; title: string } => {
    const directMap = activeResCache?.var_years_map ?? {};
    const parentMap = parentResCache?.var_years_map ?? {};
    const directYears = directMap[key] ?? directMap[key.toUpperCase()] ?? [];
    const parentYears = parentMap[key] ?? parentMap[key.toUpperCase()] ?? [];
    const cachedYears = [...new Set([...directYears, ...parentYears])];
    if (cachedYears.length === 0) return { status: 'none', title: '' };
    const reqYears: number[] = [];
    for (let y = dataset.start_year; y <= dataset.end_year; y++) reqYears.push(y);
    const hitCount = reqYears.filter((y) => cachedYears.includes(y)).length;
    const viaParent =
      activeRes.derivedFrom && parentYears.some((y) => reqYears.includes(y) && !directYears.includes(y))
        ? `（${activeRes.derivedFrom} からローカル再格子化可）`
        : '';
    if (reqYears.length > 0 && hitCount === reqYears.length) {
      return { status: 'full', title: `キャッシュ済 [${activeRes.shortLabel}] (${formatYearRanges(cachedYears)})${viaParent}` };
    }
    return {
      status: 'partial',
      title: `一部キャッシュ済 [${activeRes.shortLabel}] (${hitCount}/${reqYears.length}年 · 保有: ${formatYearRanges(cachedYears)})${viaParent}`,
    };
  };

  const fetchState = fetchJob.status;
  const fetchPct = fetchJob.pct;
  const fetchMsg = fetchJob.message;
  const handleFetchReal = onStartFetch;

  const est = estimate ?? localEstimate(dataset);
  const activePack = localPacks.find((p) => p.pack_id === activePackId && p.has_arrays);

  // Load real ERA5 field sample whenever an actual downloaded pack is selected
  useEffect(() => {
    if (!activePack) {
      setRealSample(null);
      return;
    }
    const targetVar = activePack.variables.includes(previewVar) ? previewVar : activePack.variables[0];
    if (targetVar !== previewVar) setPreviewVar(targetVar);

    let alive = true;
    fetchDatasetSampleRemote(activePack.pack_id, previewStep, targetVar).then((res) => {
      if (alive) setRealSample(res);
    });
    return () => {
      alive = false;
    };
  }, [activePack, previewStep, previewVar]);

  const toggleVar = (key: string) => {
    const exists = dataset.variables.includes(key);
    if (exists && dataset.variables.length === 1) return;
    const next = exists ? dataset.variables.filter((v) => v !== key) : [...dataset.variables, key];
    onChange({ ...dataset, variables: next });
    if (!next.includes(previewVar)) setPreviewVar(next[0]);
    else if (!exists) setPreviewVar(key);
  };

  const addVars = (keys: string[]) => {
    const added = keys.filter((k) => !dataset.variables.includes(k));
    if (added.length === 0) return;
    onChange({ ...dataset, variables: [...dataset.variables, ...added] });
    setPreviewVar(added[0]);
  };

  const handleAddRaw = () => {
    const trimmed = rawInput.trim();
    if (!trimmed) return;
    const m = /^([a-zA-Z0-9_]+)(?:@(\d{2,4}))?$/.exec(trimmed);
    if (!m) {
      setRawError('形式: variable_name または variable_name@level（例: relative_humidity@700）');
      return;
    }
    if (m[2] && !WB2_PRESSURE_LEVELS.includes(Number(m[2]))) {
      setRawError(`気圧面 ${m[2]} hPa は未対応です（${WB2_PRESSURE_LEVELS.join(', ')}）`);
      return;
    }
    setRawError(null);
    addVars([trimmed]);
    setRawInput('');
  };

  const handleProbeZarr = async () => {
    setProbing(true);
    try {
      const cat = await fetchVariableCatalogRemote(true);
      setProbeCatalog(cat);
    } finally {
      setProbing(false);
    }
  };

  const activeVarMeta = getWeatherVarMeta(previewVar);
  const syntheticField = useMemo(
    () => generateTruthField(activeVarMeta.key, previewStep * 6, 0, activeRes.latSize, activeRes.lonSize),
    [activeVarMeta.key, previewStep, activeRes.latSize, activeRes.lonSize]
  );
  const displayField = useMemo(
    () => (realSample ? new Float32Array(realSample.field) : syntheticField),
    [realSample, syntheticField]
  );
  const previewPalette = activeVarMeta.palette ?? 'geopotential';
  const previewBounds = useMemo(() => {
    if (activeVarMeta.autoScale) {
      const fallbackMin = realSample ? realSample.min : activeVarMeta.min;
      const fallbackMax = realSample ? realSample.max : activeVarMeta.max;
      return computeFieldBounds(displayField, fallbackMin, fallbackMax, previewPalette === 'diverging');
    }
    return { vmin: activeVarMeta.min, vmax: activeVarMeta.max, contourStep: activeVarMeta.contourStep };
  }, [activeVarMeta, displayField, previewPalette, realSample]);
  const previewUnit = realSample?.unit && realSample.unit !== 'raw' ? realSample.unit : activeVarMeta.unit;

  const totalPct = Math.max(1, est.train_years + est.val_years + est.test_years);
  const realPacks = localPacks.filter((p) => p.has_arrays);
  const totalCachedEntriesCount = cacheInventory?.by_resolution
    ? Object.values(cacheInventory.by_resolution).reduce((acc, r) => acc + r.entries.length, 0)
    : cacheInventory?.entries.length ?? 0;

  return (
    <div className="data-studio">
      <aside className="data-sidebar">
        {(realPacks.length > 0 || totalCachedEntriesCount > 0) && (
          <div>
            {realPacks.length > 0 && (
              <>
                <h2 className="section-title" style={{ marginBottom: 8 }}>
                  取得済みデータパック ({realPacks.length})
                </h2>
                <div className="starter-grid">
                  {realPacks.map((p) => {
                    const isSel = p.pack_id === activePackId;
                    const isArmed = armedDeletePack === p.pack_id;
                    const pRes = getResolutionSpec(p.resolution_key ?? p.config?.resolution);
                    return (
                      <div key={p.pack_id} className="pack-row-wrap">
                        <button
                          type="button"
                          className={`starter-btn ${isSel ? 'active-pack' : ''}`}
                          onClick={() => {
                            onSelectPack(p.pack_id);
                            if (p.config) onChange({ ...p.config, resolution: pRes.key });
                            setPreviewStep(0);
                          }}
                        >
                          <div style={{ minWidth: 0 }}>
                            <strong className="mono">{p.pack_id}</strong>
                            <span>
                              {pRes.shortLabel} · {p.variables.join(', ')} · {p.n_times?.toLocaleString()} steps · {p.size_mb} MB
                              {p.storage === 'cache-v1' ? ' · 共有キャッシュ' : ''}
                            </span>
                          </div>
                          <span className={`sev-badge ${isSel ? 'sev-ok' : 'sev-info'}`}>
                            {isSel ? '使用中' : '選択'}
                          </span>
                        </button>
                        {onDeletePack && (
                          <button
                            type="button"
                            className={`pack-del-btn ${isArmed ? 'armed' : ''}`}
                            title={isArmed ? 'もう一度クリックで削除（共有キャッシュは維持）' : 'パックを削除（共有キャッシュは保持されます）'}
                            onClick={async () => {
                              if (!isArmed) {
                                setArmedDeletePack(p.pack_id);
                                setPackDeleteError(null);
                                return;
                              }
                              const res = await onDeletePack(p.pack_id);
                              setArmedDeletePack(null);
                              if (!res.ok) setPackDeleteError(res.error ?? '削除できませんでした');
                              else setPackDeleteError(null);
                            }}
                            onBlur={() => setArmedDeletePack((cur) => (cur === p.pack_id ? null : cur))}
                          >
                            {isArmed ? '削除?' : <Trash2 size={12} />}
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>
                {packDeleteError && (
                  <div style={{ fontSize: 10.5, color: 'var(--err)', marginTop: 4 }}>{packDeleteError}</div>
                )}
              </>
            )}

            {cacheInventory && totalCachedEntriesCount > 0 && (
              <div className="cache-summary-box">
                <button
                  type="button"
                  className="cache-summary-toggle"
                  aria-expanded={cacheOpen}
                  onClick={() => setCacheOpen((o) => !o)}
                >
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                    {cacheOpen ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                    共有 ERA5 キャッシュ
                  </span>
                  <span className="mono" style={{ fontSize: 10, color: 'var(--cobalt)' }}>
                    {activeResCache?.entries.length ?? 0} 要素 ({activeRes.shortLabel}) · {cacheInventory.all_resolutions_total_mb ?? cacheInventory.total_size_mb} MB
                  </span>
                </button>
                {cacheOpen && (
                  <div className="cache-summary-list">
                    {cacheInventory.by_resolution && (
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 4 }}>
                        {RESOLUTION_OPTIONS.map((ro) => {
                          const ri = cacheInventory.by_resolution?.[ro.key];
                          if (!ri || ri.entries.length === 0) return null;
                          return (
                            <span key={ro.key} className="domain-chip domain-Grid mono" style={{ fontSize: 9.5 }}>
                              {ro.shortLabel}: {ri.entries.length}要素 ({ri.total_size_mb} MB)
                            </span>
                          );
                        })}
                      </div>
                    )}
                    {(activeResCache?.entries ?? []).length > 0 ? (
                      (activeResCache?.entries ?? []).map((entry) => (
                        <div key={entry.cache_id} style={{ display: 'flex', justifyContent: 'space-between', gap: 6 }}>
                          <span className="mono">
                            <strong>{entry.canonical_key}</strong> ({formatYearRanges(entry.years)})
                          </span>
                          <span className="mono" style={{ color: 'var(--ink-muted)', flexShrink: 0 }}>
                            {entry.size_mb} MB{entry.has_clim ? ' +気候値' : ''}
                          </span>
                        </div>
                      ))
                    ) : (
                      <div style={{ fontSize: 10, color: 'var(--ink-muted)' }}>
                        {activeRes.shortLabel} の直接キャッシュはまだありません。
                        {activeRes.derivedFrom && (parentResCache?.entries.length ?? 0) > 0
                          ? `（${activeRes.derivedFrom} キャッシュ ${parentResCache!.entries.length} 要素からローカル変換可能）`
                          : ''}
                      </div>
                    )}
                    <div style={{ fontSize: 9.5, color: 'var(--ink-muted)', marginTop: 2 }}>
                      解像度ごとに 6時間間隔で (要素×年) 単位保存。240×121 キャッシュがあれば 128×64 へ DL なしで再格子化できます。
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        <div>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
            <h2 className="section-title">空間解像度（Resolution）</h2>
            <span className="mono" style={{ fontSize: 10, color: 'var(--cobalt)' }}>
              {activeRes.deg}° · {activeRes.lonSize}×{activeRes.latSize}
            </span>
          </div>
          <div className="seg-group" style={{ width: '100%' }}>
            {RESOLUTION_OPTIONS.map((ro) => (
              <button
                key={ro.key}
                id={`res-btn-${ro.key}`}
                type="button"
                className={`seg-btn mono ${activeRes.key === ro.key ? 'active' : ''}`}
                style={{ flex: 1, fontSize: 10.5, padding: '5px 4px' }}
                title={`${ro.label} — ${ro.note}`}
                onClick={() => onChange({ ...dataset, resolution: ro.key as ResolutionKey })}
              >
                {ro.shortLabel}
              </button>
            ))}
          </div>
          <div style={{ fontSize: 10, color: 'var(--ink-muted)', marginTop: 5, lineHeight: 1.4 }}>
            {activeRes.note}
            <br />
            <span className="mono" style={{ color: 'var(--cobalt)' }}>
              ViT 推奨 patch_size: {activeRes.recommendedPatchSize}×{activeRes.recommendedPatchSize}
            </span>
            {activeRes.hasPoles ? ' · 奇数緯度 (121) 自動パディング対応' : ''}
          </div>
        </div>

        <div>
          <h2 className="section-title" style={{ marginBottom: 8 }}>スターターパック（新規取得プリセット）</h2>
          <div className="starter-grid">
            {STARTER_PACKS.map((p) => {
              const scale = (activeRes.latSize * activeRes.lonSize) / (32 * 64);
              const baseNum = Number(p.badge.replace(/[^0-9.]/g, '')) || 45;
              const scaledMb = Math.round(baseNum * scale);
              const badgeStr = scaledMb >= 1024 ? `~${(scaledMb / 1024).toFixed(1)} GB` : `~${scaledMb} MB`;
              return (
                <button
                  key={p.id}
                  id={`starter-${p.id}`}
                  type="button"
                  className="starter-btn"
                  onClick={() => {
                    const next = { ...dataset, ...p.cfg };
                    onChange(next);
                    setPreviewVar(next.variables[0]);
                  }}
                >
                  <div>
                    <strong>{p.title}</strong>
                    <span>{p.desc}</span>
                  </div>
                  <span className="domain-chip domain-Grid">{badgeStr}</span>
                </button>
              );
            })}
          </div>
        </div>

        <div>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
            <h2 className="section-title">ERA5 予報変数（Prognostic）</h2>
            <span className="mono" style={{ fontSize: 10, color: 'var(--cobalt)' }}>
              {dataset.variables.length} 要素
            </span>
          </div>
          <div className="var-subhead">
            <span>定番 5 要素（クイック選択）</span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 9.5 }}>
              <span className="cache-dot" /> 全年キャッシュ済
            </span>
          </div>
          <div className="var-grid">
            {WEATHER_VARS.map((v) => {
              const checked = dataset.variables.includes(v.key);
              const ci = getVarCacheInfo(v.key);
              return (
                <label
                  key={v.key}
                  className={`checkbox-row ${checked ? 'checked' : ''}`}
                  title={ci.title ? `${v.desc}\n${ci.title}` : v.desc}
                >
                  <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <input
                      id={`var-toggle-${v.key}`}
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleVar(v.key)}
                    />
                    <strong className="mono" style={{ fontSize: 11.5 }}>{v.key}</strong>
                    {ci.status !== 'none' && (
                      <span
                        className={`cache-dot ${ci.status === 'partial' ? 'cache-dot-partial' : ''}`}
                        title={ci.title}
                      />
                    )}
                  </span>
                  <span style={{ fontSize: 10, color: 'var(--ink-muted)' }}>{v.unit}</span>
                </label>
              );
            })}
          </div>

          {customVars.length > 0 && (
            <div style={{ marginTop: 6 }}>
              <div className="var-subhead" style={{ marginBottom: 3 }}>
                <span>追加中の ERA5 要素（{customVars.length}）</span>
              </div>
              <div className="custom-var-chips" aria-label="追加中の ERA5 要素">
                {customVars.map((key) => {
                  const meta = getWeatherVarMeta(key);
                  const ci = getVarCacheInfo(key);
                  return (
                    <span
                      key={key}
                      className="custom-var-chip mono"
                      title={`${meta.name} (${meta.unit})${ci.title ? ` · ${ci.title}` : ''} — クリックでプレビュー`}
                      onClick={() => setPreviewVar(key)}
                    >
                      {ci.status !== 'none' && (
                        <span
                          className={`cache-dot ${ci.status === 'partial' ? 'cache-dot-partial' : ''}`}
                          title={ci.title}
                        />
                      )}
                      {key}
                      <button
                        type="button"
                        aria-label={`${key} を削除`}
                        onClick={(e) => {
                          e.stopPropagation();
                          toggleVar(key);
                        }}
                      >
                        <X size={11} />
                      </button>
                    </span>
                  );
                })}
              </div>
            </div>
          )}

          <button
            id="btn-toggle-era5-picker"
            type="button"
            className="btn btn-sm era5-picker-toggle"
            aria-expanded={pickerOpen}
            onClick={() => setPickerOpen((o) => !o)}
          >
            {pickerOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            <Plus size={12} />
            他の気圧面・地上要素を選択
          </button>

          {pickerOpen && (
            <div className="era5-picker-drawer">
              <div className="seg-group" style={{ width: '100%' }}>
                <button
                  type="button"
                  className={`seg-btn ${pickerTab === 'upper' ? 'active' : ''}`}
                  style={{ fontSize: 10.5 }}
                  onClick={() => setPickerTab('upper')}
                >
                  気圧面 (13層)
                </button>
                <button
                  type="button"
                  className={`seg-btn ${pickerTab === 'surface' ? 'active' : ''}`}
                  style={{ fontSize: 10.5 }}
                  onClick={() => setPickerTab('surface')}
                >
                  地上 (単層)
                </button>
                <button
                  type="button"
                  className={`seg-btn ${pickerTab === 'raw' ? 'active' : ''}`}
                  style={{ fontSize: 10.5 }}
                  onClick={() => setPickerTab('raw')}
                >
                  Zarr 直接指定
                </button>
              </div>

              {pickerTab === 'upper' && (
                <>
                  <div className="era5-quick-row">
                    <button
                      type="button"
                      className="era5-pill-btn"
                      onClick={() => addVars(['Z850', 'Z300'])}
                    >
                      + 傾圧3層 (Z850/Z300)
                    </button>
                    <button
                      type="button"
                      className="era5-pill-btn"
                      onClick={() => addVars(['U250', 'V250'])}
                    >
                      + ジェット (U250/V250)
                    </button>
                    <button
                      type="button"
                      className="era5-pill-btn"
                      onClick={() => addVars(['Q700', 'Q850'])}
                    >
                      + 水蒸気 (Q700/Q850)
                    </button>
                  </div>
                  <div className="era5-quick-row">
                    {WB2_UPPER_FAMILIES.map((f) => (
                      <button
                        key={f.prefix}
                        type="button"
                        className={`era5-pill-btn mono ${selectedFamily === f.prefix ? 'active' : ''}`}
                        title={`${f.name} (${f.unit}) — ${f.desc}`}
                        onClick={() => setSelectedFamily(f.prefix)}
                      >
                        {f.prefix}
                      </button>
                    ))}
                  </div>
                  {(() => {
                    const fam = WB2_UPPER_FAMILIES.find((f) => f.prefix === selectedFamily) ?? WB2_UPPER_FAMILIES[0];
                    return (
                      <>
                        <div style={{ fontSize: 10, color: 'var(--ink-muted)' }}>
                          <strong style={{ color: 'var(--ink-secondary)' }}>{fam.name}</strong> ({fam.unit}) — {fam.desc}
                        </div>
                        <div className="era5-level-grid">
                          {WB2_PRESSURE_LEVELS.map((lvl) => {
                            const key = `${fam.prefix}${lvl}`;
                            const active = dataset.variables.includes(key);
                            const ci = getVarCacheInfo(key);
                            return (
                              <button
                                key={key}
                                type="button"
                                className={`era5-pill-btn mono ${active ? 'active' : ''}`}
                                disabled={active && dataset.variables.length === 1}
                                title={`${active ? `${key} を解除` : `${key} を追加`}${ci.title ? ` · ${ci.title}` : ''}`}
                                onClick={() => toggleVar(key)}
                                style={{ display: 'inline-flex', alignItems: 'center', justifyContent: 'center', gap: 3 }}
                              >
                                {lvl}
                                {ci.status !== 'none' && !active && (
                                  <span
                                    className={`cache-dot ${ci.status === 'partial' ? 'cache-dot-partial' : ''}`}
                                  />
                                )}
                              </button>
                            );
                          })}
                        </div>
                      </>
                    );
                  })()}
                </>
              )}

              {pickerTab === 'surface' && (
                <div className="era5-surface-grid">
                  {WB2_SURFACE_VARS.map((s) => {
                    const active = dataset.variables.includes(s.key);
                    const ci = getVarCacheInfo(s.key);
                    return (
                      <button
                        key={s.key}
                        type="button"
                        className={`era5-surface-btn ${active ? 'active' : ''}`}
                        disabled={active && dataset.variables.length === 1}
                        title={ci.title ? `${s.desc}\n${ci.title}` : s.desc}
                        onClick={() => toggleVar(s.key)}
                      >
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          <strong className="mono">{s.key}</strong> {s.name}
                          {ci.status !== 'none' && (
                            <span
                              className={`cache-dot ${ci.status === 'partial' ? 'cache-dot-partial' : ''}`}
                              title={ci.title}
                            />
                          )}
                        </span>
                        <span className="mono" style={{ fontSize: 9.5, color: 'var(--ink-muted)', flexShrink: 0 }}>
                          {s.unit}
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}

              {pickerTab === 'raw' && (
                <>
                  <div style={{ display: 'flex', gap: 5 }}>
                    <input
                      type="text"
                      className="input mono"
                      style={{ flex: 1, fontSize: 11, padding: '4px 7px' }}
                      placeholder="例: relative_humidity@700"
                      value={rawInput}
                      onChange={(e) => {
                        setRawInput(e.target.value);
                        if (rawError) setRawError(null);
                      }}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          handleAddRaw();
                        }
                      }}
                    />
                    <button type="button" className="btn btn-sm btn-primary" onClick={handleAddRaw}>
                      追加
                    </button>
                  </div>
                  {rawError && (
                    <div style={{ fontSize: 10, color: 'var(--crimson)' }}>{rawError}</div>
                  )}
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={probing}
                    onClick={handleProbeZarr}
                  >
                    <RefreshCw size={11} className={probing ? 'spin' : undefined} />
                    {probing ? 'Zarr を確認中...' : 'WB2 Zarr 変数一覧を取得'}
                  </button>
                  {probeCatalog?.probed === false && probeCatalog.probe_error && (
                    <div style={{ fontSize: 10, color: 'var(--crimson)' }}>
                      取得失敗: {probeCatalog.probe_error}
                    </div>
                  )}
                  {probeCatalog?.probed && (
                    <div className="era5-probe-list">
                      {(probeCatalog.zarr_upper ?? []).map((item) => {
                        const key = `${item.wb2_name}@500`;
                        const active = dataset.variables.includes(key);
                        return (
                          <button
                            key={key}
                            type="button"
                            className={`era5-pill-btn mono ${active ? 'active' : ''}`}
                            title={`${item.long_name} (${item.unit}) — クリックで @500 を追加（入力欄で高度変更可）`}
                            onClick={() => addVars([key])}
                          >
                            {item.wb2_name}@500
                          </button>
                        );
                      })}
                      {(probeCatalog.zarr_surface ?? []).map((item) => {
                        const active = dataset.variables.includes(item.wb2_name);
                        return (
                          <button
                            key={item.wb2_name}
                            type="button"
                            className={`era5-pill-btn mono ${active ? 'active' : ''}`}
                            title={`${item.long_name} (${item.unit})`}
                            onClick={() => addVars([item.wb2_name])}
                          >
                            {item.wb2_name}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </>
              )}
            </div>
          )}
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {(() => {
            const activeStatic = resolveStaticFeatures(dataset);
            const activeForcing = resolveForcingFeatures(dataset);
            const cStatic = countStaticChannels(dataset);
            const cForcing = countForcingChannels(dataset);

            const toggleStaticFeat = (k: StaticFeatureKey) => {
              const next = activeStatic.includes(k)
                ? activeStatic.filter((x) => x !== k)
                : [...activeStatic, k];
              onChange({ ...dataset, static_features: next, use_static: next.length > 0 });
            };
            const toggleForcingFeat = (k: ForcingFeatureKey) => {
              const next = activeForcing.includes(k)
                ? activeForcing.filter((x) => x !== k)
                : [...activeForcing, k];
              onChange({ ...dataset, forcing_features: next, use_forcing: next.length > 0 });
            };

            return (
              <>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <h2 className="section-title">静的場・既知強制力（個別 ON/OFF）</h2>
                  <span className="mono" style={{ fontSize: 10, color: 'var(--cobalt)' }}>
                    +{cStatic + cForcing}ch
                  </span>
                </div>
                <div style={{ fontSize: 10.5, color: 'var(--ink-muted)', lineHeight: 1.35 }}>
                  取得済みデータパックのまま<strong>再ダウンロード不要</strong>で入力特徴量を自由に ON/OFF して実験できます。
                </div>

                <div className="feature-subbox">
                  <div className="feature-subhead">
                    <strong>
                      <TermTip
                        title="Static（静的場）"
                        tip="時刻によらず一定の地球上の地理情報（地形高度・海陸マスク・緯度経度の周期座標）。山岳波や大陸・海洋の熱容量差、コリオリ力の緯度依存をモデルに伝えます。"
                      >
                        Static 静的場（{cStatic}ch）
                      </TermTip>
                    </strong>
                    <div style={{ display: 'flex', gap: 4 }}>
                      <button
                        type="button"
                        className="btn-link"
                        onClick={() =>
                          onChange({
                            ...dataset,
                            static_features: STATIC_FEATURE_OPTIONS.map((o) => o.key),
                            use_static: true,
                          })
                        }
                      >
                        全ON
                      </button>
                      <button
                        type="button"
                        className="btn-link"
                        onClick={() =>
                          onChange({ ...dataset, static_features: [], use_static: false })
                        }
                      >
                        全OFF
                      </button>
                    </div>
                  </div>
                  <div className="feature-check-list">
                    {STATIC_FEATURE_OPTIONS.map((opt) => {
                      const on = activeStatic.includes(opt.key);
                      return (
                        <label
                          key={opt.key}
                          className={`checkbox-row compact ${on ? 'checked' : ''}`}
                          title={opt.desc}
                        >
                          <span style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 }}>
                            <input
                              id={`static-toggle-${opt.key}`}
                              type="checkbox"
                              checked={on}
                              onChange={() => toggleStaticFeat(opt.key)}
                            />
                            <span style={{ minWidth: 0 }}>
                              <strong style={{ fontSize: 11, display: 'block' }}>{opt.label}</strong>
                              <span style={{ fontSize: 9.5, color: 'var(--ink-muted)', display: 'block' }}>
                                {opt.desc}
                              </span>
                            </span>
                          </span>
                          <span className="mono" style={{ fontSize: 10, color: 'var(--ink-muted)', flexShrink: 0 }}>
                            {opt.channels}ch
                          </span>
                        </label>
                      );
                    })}
                  </div>
                </div>

                <div className="feature-subbox">
                  <div className="feature-subhead">
                    <strong>
                      <TermTip
                        title="Forcing（既知強制力）"
                        tip="予報時刻から解析的に決まる外部強制（季節周期 DOY・時刻サイクル UTC・大気上端日射量 TOA Solar）。ロールアウト時も真値不要で正確に入力でき、季節変動や日変化の表現に効きます。"
                      >
                        Forcing 既知強制力（{cForcing}ch）
                      </TermTip>
                    </strong>
                    <div style={{ display: 'flex', gap: 4 }}>
                      <button
                        type="button"
                        className="btn-link"
                        onClick={() =>
                          onChange({
                            ...dataset,
                            forcing_features: FORCING_FEATURE_OPTIONS.map((o) => o.key),
                            use_forcing: true,
                          })
                        }
                      >
                        全ON
                      </button>
                      <button
                        type="button"
                        className="btn-link"
                        onClick={() =>
                          onChange({ ...dataset, forcing_features: [], use_forcing: false })
                        }
                      >
                        全OFF
                      </button>
                    </div>
                  </div>
                  <div className="feature-check-list">
                    {FORCING_FEATURE_OPTIONS.map((opt) => {
                      const on = activeForcing.includes(opt.key);
                      return (
                        <label
                          key={opt.key}
                          className={`checkbox-row compact ${on ? 'checked' : ''}`}
                          title={opt.desc}
                        >
                          <span style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 }}>
                            <input
                              id={`forcing-toggle-${opt.key}`}
                              type="checkbox"
                              checked={on}
                              onChange={() => toggleForcingFeat(opt.key)}
                            />
                            <span style={{ minWidth: 0 }}>
                              <strong style={{ fontSize: 11, display: 'block' }}>{opt.label}</strong>
                              <span style={{ fontSize: 9.5, color: 'var(--ink-muted)', display: 'block' }}>
                                {opt.desc}
                              </span>
                            </span>
                          </span>
                          <span className="mono" style={{ fontSize: 10, color: 'var(--ink-muted)', flexShrink: 0 }}>
                            {opt.channels}ch
                          </span>
                        </label>
                      );
                    })}
                  </div>
                </div>
              </>
            );
          })()}
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <h2 className="section-title">時間設定</h2>
          <div className="field">
            <span className="field-label">
              <TermTip
                title="時間間隔（Δt / Step）"
                tip="モデルの 1 ステップあたりの予報間隔です。6h が WeatherBench 2 標準（GraphCast / Pangu 等と同じ）。12h / 24h にするとサンプル数が減り軽量になりますが、速い総観擾乱の表現が粗くなります。"
              >
                時間間隔（Step）
              </TermTip>
            </span>
            <div className="seg-group">
              {([6, 12, 24] as const).map((h) => (
                <button
                  key={h}
                  type="button"
                  className={`seg-btn ${dataset.step_hours === h ? 'active' : ''}`}
                  onClick={() => onChange({ ...dataset, step_hours: h })}
                >
                  {h}h
                </button>
              ))}
            </div>
          </div>

          <div className="field">
            <span className="field-label">
              <TermTip
                title="入力履歴ステップ（History）"
                tip="モデルに入力する過去時刻の数です。2 時刻 (x_{t-1}, x_t) にすると時間変化（傾向・移動速度）を捉えられるため、特に風速 U/V がない Z500 単体構成では精度が大きく向上します。"
              >
                入力履歴ステップ（History）
              </TermTip>
            </span>
            <div className="seg-group">
              {([1, 2] as const).map((hs) => (
                <button
                  key={hs}
                  id={`history-btn-${hs}`}
                  type="button"
                  className={`seg-btn ${dataset.history_steps === hs ? 'active' : ''}`}
                  onClick={() => onChange({ ...dataset, history_steps: hs })}
                >
                  {hs === 1 ? '1時刻 (x_t)' : '2時刻 (x_{t-1}, x_t)'}
                </button>
              ))}
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
            <div className="field">
              <label className="field-label" htmlFor="start-year-input">開始年</label>
              <input
                id="start-year-input"
                type="number"
                className="input mono"
                min={1959}
                max={dataset.end_year - 1}
                value={dataset.start_year}
                onChange={(e) => onChange({ ...dataset, start_year: Number(e.target.value) })}
              />
            </div>
            <div className="field">
              <label className="field-label" htmlFor="end-year-input">終了年</label>
              <input
                id="end-year-input"
                type="number"
                className="input mono"
                min={dataset.start_year + 1}
                max={2022}
                value={dataset.end_year}
                onChange={(e) => onChange({ ...dataset, end_year: Number(e.target.value) })}
              />
            </div>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
            <div className="field">
              <label className="field-label" htmlFor="train-end-input">
                <TermTip
                  title="Train 終了年（時間リーク防止）"
                  tip="開始年〜この年までを学習データとして使用します。入力の標準化統計量（平均・標準偏差）も Train 期間のみから計算し、検証・テスト期間の情報リークを防ぎます。"
                >
                  Train 終了年
                </TermTip>
              </label>
              <input
                id="train-end-input"
                type="number"
                className="input mono"
                min={dataset.start_year}
                max={dataset.end_year - 1}
                value={dataset.train_end_year}
                onChange={(e) => onChange({ ...dataset, train_end_year: Number(e.target.value), val_year: Math.max(Number(e.target.value) + 1, dataset.val_year) })}
              />
            </div>
            <div className="field">
              <label className="field-label" htmlFor="val-year-input">
                <TermTip
                  title="Val 年（検証・テスト境界）"
                  tip="学習中の Val Loss 監視・ベストチェックポイント選定に使う年です。Val 年より後ろの年（Val+1〜終了年）が、学習に一切使われないテスト期間（Verification 評価用）になります。"
                >
                  Val 年
                </TermTip>
              </label>
              <input
                id="val-year-input"
                type="number"
                className="input mono"
                min={dataset.train_end_year}
                max={dataset.end_year}
                value={dataset.val_year}
                onChange={(e) => onChange({ ...dataset, val_year: Number(e.target.value) })}
              />
            </div>
          </div>
        </div>
      </aside>

      <main className="data-main">
        <div className="kpi-row">
          <div className="kpi-item">
            <div className="kpi-label">データ容量（fp32 / fp16）</div>
            <div className="kpi-val">{est.size_fp32_mb.toFixed(0)} MB</div>
            <div className="kpi-sub">fp16 換算: {est.size_fp16_mb.toFixed(0)} MB</div>
          </div>
          <div className="kpi-item">
            <div className="kpi-label">推定 RAM 展開サイズ</div>
            <div className="kpi-val">{est.ram_estimated_gb.toFixed(2)} GB</div>
            <div className="kpi-sub">
              {est.fits_colab_t4_ram ? 'Colab 無料枠 (12.7GB) OK' : 'ローカル 16GB+ 推奨'}
            </div>
          </div>
          <div className="kpi-item">
            <div className="kpi-label">総サンプル数</div>
            <div className="kpi-val">{est.samples_total.toLocaleString()}</div>
            <div className="kpi-sub">Train: {est.samples_train.toLocaleString()} 件</div>
          </div>
          <div className="kpi-item">
            <div className="kpi-label">モデル入力チャネル合計</div>
            <div className="kpi-val">
              {est.channels_prog * dataset.history_steps + est.channels_static + est.channels_forcing} ch
            </div>
            <div className="kpi-sub">
              Prog {est.channels_prog}×{dataset.history_steps} + S {est.channels_static} + F {est.channels_forcing}
            </div>
          </div>
        </div>

        <section className="surface-panel">
          <div className="panel-header">
            <h2>WeatherBench 2 データ取得 &amp; 時間リーク防止分割</h2>
            <span className="sev-badge sev-ok">
              <ShieldCheck size={12} />
              年ブロック分割（リークなし）
            </span>
          </div>
          <div className="surface-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div className="uri-box">{est.zarr_uri}</div>
            <div className="split-bar" aria-label="Train Val Test 年分割バー">
              <div className="split-seg split-train" style={{ width: `${(est.train_years / totalPct) * 100}%` }}>
                Train ({est.train_years}年)
              </div>
              {est.val_years > 0 && (
                <div className="split-seg split-val" style={{ width: `${Math.max(8, (est.val_years / totalPct) * 100)}%` }}>
                  Val
                </div>
              )}
              {est.test_years > 0 && (
                <div className="split-seg split-test" style={{ width: `${Math.max(10, (est.test_years / totalPct) * 100)}%` }}>
                  Test ({est.test_years}年)
                </div>
              )}
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: 'var(--ink-secondary)' }}>
              <Info size={13} style={{ flexShrink: 0, color: 'var(--cobalt)' }} />
              <span>
                1990–2019 公式 ERA5 気候値 Zarr も同時取得し、Train 期間のみで標準化統計量（mean / std / diff_std）を計算します。
              </span>
            </div>

            {(() => {
              const totalVy = est.cache_total_var_years ?? 0;
              const hitVy = est.cache_hit_var_years ?? 0;
              const missVy = est.cache_missing_var_years ?? 0;
              const missMb = est.cache_missing_mb ?? 0;
              const allReady = Boolean(est.cache_all_ready) && totalVy > 0;
              const partial = !allReady && hitVy > 0 && totalVy > 0;
              const missDetails = est.cache_missing_details ?? [];

              const btnLabel =
                fetchState === 'fetching'
                  ? `処理中 (${fetchPct}%)...`
                  : allReady
                    ? est.cache_pack_exists
                      ? '既存パックを更新（DL不要）'
                      : 'キャッシュからパック作成（DL不要）'
                    : partial && health.xarray_available
                      ? `差分のみ ERA5 取得（${missVy}件）`
                      : health.xarray_available
                        ? 'ERA5 データを取得 (WB2 GCS)'
                        : '取得デモを実行（manifest保存）';

              const etaLabel = allReady
                ? 'ローカルキャッシュのみ使用（約 1 秒）'
                : partial
                  ? `差分のみ · 推定 約 ${est.cache_delta_eta_sec ?? est.download_eta_sec} 秒`
                  : `APIキー不要 · 推定 約 ${est.download_eta_sec} 秒 · 取得後は (要素×年) 単位で共有キャッシュに保存されます`;

              return (
                <>
                  {allReady && (
                    <div className="cache-banner cache-banner-ready">
                      <strong>全 {totalVy} 件キャッシュ済 · 差分DL 0 MB（約 1 秒）</strong>
                      <span style={{ fontSize: 10.5 }}>
                        選択した要素・期間・間隔（{dataset.step_hours}h）は 6h 共有キャッシュからローカル組み立てできます。
                      </span>
                    </div>
                  )}
                  {partial && (
                    <div className="cache-banner cache-banner-delta">
                      <strong>
                        キャッシュ再利用 {hitVy}/{totalVy} 件 · 差分DL 約 {missMb.toFixed(0)} MB（約 {est.cache_delta_eta_sec ?? est.download_eta_sec} 秒）
                      </strong>
                      {missDetails.length > 0 && (
                        <span style={{ fontSize: 10 }}>
                          未取得:{' '}
                          {missDetails
                            .slice(0, 5)
                            .map((d) =>
                              d.missing_years.length > 0
                                ? `${d.variable} (${formatYearRanges(d.missing_years)})`
                                : `${d.variable} (気候値)`
                            )
                            .join(' / ')}
                          {missDetails.length > 5 ? ` 他 ${missDetails.length - 5} 件` : ''}
                        </span>
                      )}
                    </div>
                  )}
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginTop: 4, flexWrap: 'wrap' }}>
                    <button
                      id="btn-fetch-wb2"
                      type="button"
                      className="btn btn-primary"
                      onClick={handleFetchReal}
                      disabled={fetchState === 'fetching'}
                    >
                      <CloudDownload size={14} />
                      {btnLabel}
                    </button>
                    <span style={{ fontSize: 11, color: 'var(--ink-muted)' }}>{etaLabel}</span>
                  </div>
                </>
              );
            })()}

            {fetchState !== 'idle' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{
                      width: `${fetchPct}%`,
                      background:
                        fetchState === 'done'
                          ? 'var(--ok)'
                          : fetchState === 'error'
                            ? 'var(--err)'
                            : 'var(--cobalt)',
                    }}
                  />
                </div>
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 6,
                    fontSize: 11,
                    color:
                      fetchState === 'done'
                        ? 'var(--ok)'
                        : fetchState === 'error'
                          ? 'var(--err)'
                          : 'var(--ink-secondary)',
                  }}
                >
                  {fetchState === 'done' && <CheckCircle2 size={13} />}
                  <span>{fetchMsg}</span>
                </div>
              </div>
            )}
          </div>
        </section>

        <section className="surface-panel">
          <div className="panel-header">
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8, minWidth: 0, flexWrap: 'wrap' }}>
              <h2 style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <Database size={14} />
                {realSample
                  ? `データパック プレビュー (${realSample.lon_size ?? activeRes.lonSize}×${realSample.lat_size ?? activeRes.latSize}) — ${realSample.timestamp}`
                  : `ERA5 ${activeRes.shortLabel} サンプルプレビュー`}
              </h2>
              {realSample ? (
                <span className="sev-badge sev-ok mono" style={{ fontSize: 10 }}>
                  パック読込済 · {realSample.min.toFixed(1)}..{realSample.max.toFixed(1)} {realSample.unit} · {realSample.n_times.toLocaleString()} steps
                </span>
              ) : (
                <span className="sev-badge sev-info" style={{ fontSize: 10 }}>
                  合成プレビュー
                </span>
              )}
              <HelpTip title="プレビューと座標系について" align="left">
                {realSample ? (
                  <>
                    <p style={{ margin: '0 0 6px' }}>
                      <strong>取得済みデータパックを表示中</strong>（Pack: <code className="mono">{realSample.pack_id}</code> / {realSample.lon_size ?? activeRes.lonSize}×{realSample.lat_size ?? activeRes.latSize}）
                    </p>
                  </>
                ) : (
                  <p style={{ margin: '0 0 6px' }}>
                    上の「ERA5 データを取得」を実行すると、GCS から ERA5 {activeRes.shortLabel} 格子と気候値を取得して学習・検証に使えます。
                  </p>
                )}
                <p style={{ margin: 0 }}>
                  <strong>0°–360° 座標</strong>: WeatherBench 2 標準に合わせて日本・太平洋を日付変更線で分断せず表示します。Circular / Spherical パディングは Tab 2 で切替できます。
                </p>
              </HelpTip>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <select
                id="preview-var-select"
                className="select"
                style={{ width: 110 }}
                value={previewVar}
                onChange={(e) => setPreviewVar(e.target.value)}
              >
                {(activePack?.variables ?? dataset.variables).map((v) => (
                  <option key={v} value={v}>{v}</option>
                ))}
              </select>
              <span className="mono" style={{ fontSize: 11, color: 'var(--ink-secondary)', minWidth: 64 }}>
                {realSample ? `#${realSample.index}` : `t = +${previewStep * 6}h`}
              </span>
              <input
                type="range"
                className="range-input"
                style={{ width: 140 }}
                min={0}
                max={realSample ? Math.max(1, realSample.n_times - 1) : 20}
                step={realSample ? Math.max(1, Math.floor(realSample.n_times / 120)) : 1}
                value={previewStep}
                onChange={(e) => setPreviewStep(Number(e.target.value))}
              />
            </div>
          </div>
          <div className="surface-body" style={{ padding: '10px 14px' }}>
            <div style={{ maxWidth: 880, margin: '0 auto' }}>
              <WeatherMapCanvas
                field={displayField}
                latSize={realSample?.lat_size ?? activeRes.latSize}
                lonSize={realSample?.lon_size ?? activeRes.lonSize}
                title={`${activeVarMeta.key} — ${activeVarMeta.name}`}
                subtitle={
                  realSample
                    ? `${realSample.timestamp} (${realSample.lon_size ?? activeRes.lonSize}×${realSample.lat_size ?? activeRes.latSize} · ${realSample.pack_id})`
                    : `${activeRes.label} · 0°–360° Equirectangular`
                }
                unit={previewUnit}
                palette={previewPalette}
                vmin={previewBounds.vmin}
                vmax={previewBounds.vmax}
                contourStep={previewBounds.contourStep}
              />
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}
