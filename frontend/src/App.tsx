import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  checkHealth,
  deleteDatasetPackRemote,
  deleteLossRemote,
  deleteModelRemote,
  estimateDataRemote,
  fetchDemoDataRemote,
  fetchPresets,
  getActiveFetchJobsRemote,
  getDataCacheRemote,
  getFetchStatusRemote,
  listDatasetsRemote,
  listLossesRemote,
  listSavedModelsRemote,
  listVerifyRunsRemote,
  patchModelRemote,
  saveLossRemote,
  saveModelRemote,
  startRealFetchRemote,
  validateGraphRemote,
} from './api/client';
import { DataStudio, type FetchJobState } from './components/DataStudio';
import { ModelEditor } from './components/ModelEditor';
import { QuickstartBanner } from './components/QuickstartBanner';
import { TopNav, type StudioTab } from './components/TopNav';
import { TrainForecastLab } from './components/TrainForecastLab';
import { VerificationLab } from './components/VerificationLab';
import { validateLocal } from './engine/graphValidator';
import { BUILTIN_PRESETS, cloneIR } from './engine/presets';
import {
  DEFAULT_LOSS_CONFIG,
  DEFAULT_LR_SCHEDULE_CONFIG,
  resolveForcingFeatures,
  resolveStaticFeatures,
  type CacheInventory,
  type DataEstimate,
  type DatasetConfig,
  type HealthInfo,
  type LocalDataPack,
  type LossConfig,
  type LossPresetItem,
  type ModelIR,
  type SavedModelRecord,
  type SavedRunMeta,
  type TrainConfig,
  type ValidationResult,
} from './types/modelIr';
import { resolveEffectiveStageSpans, resolveLRScheduleConfig } from './engine/lrSchedule';

const DEFAULT_DATASET: DatasetConfig = {
  variables: ['Z500', 'T850', 'U500', 'V500', 'MSLP'],
  resolution: '64x32',
  start_year: 2015,
  end_year: 2020,
  step_hours: 6,
  history_steps: 2,
  use_static: true,
  use_forcing: true,
  static_features: ['orography', 'land_sea_mask', 'lat_sincos', 'lon_sincos'],
  forcing_features: ['doy_sincos', 'hour_sincos'],
  train_end_year: 2018,
  val_year: 2019,
};

const DEFAULT_TRAIN_CONFIG: TrainConfig = {
  epochs: 12,
  batch_size: 16,
  learning_rate: 0.001,
  lr_schedule: {
    ...DEFAULT_LR_SCHEDULE_CONFIG,
    warmup_epochs: 1,
    use_stage_lr_scales: true,
  },
  weight_decay: 1e-4,
  grad_clip: 1.0,
  loss_type: 'composite',
  loss_config: { ...DEFAULT_LOSS_CONFIG },
  rollout_curriculum: true,
  rollout_schedule: [
    { steps: 1, epochs: 6, lr_scale: 1.0 },
    { steps: 2, epochs: 3, lr_scale: 0.5 },
    { steps: 4, epochs: 3, lr_scale: 0.25 },
  ],
  seed: 42,
  device: 'auto',
  max_batches_per_epoch: 0,
  eval_inits: 24,
  run_name: '',
  run_note: '',
  folder: '',
};

const LOCAL_MODELS_KEY = 'atmostoy_saved_models_v1';
const QUICKSTART_DISMISSED_KEY = 'atmostoy_quickstart_dismissed_v1';
const MAX_IR_HISTORY = 40;

function loadLocalModelsFallback(): SavedModelRecord[] {
  try {
    const raw = window.localStorage.getItem(LOCAL_MODELS_KEY);
    if (!raw) return [];
    return JSON.parse(raw) as SavedModelRecord[];
  } catch {
    return [];
  }
}

function loadQuickstartDismissed(): boolean {
  try {
    return window.localStorage.getItem(QUICKSTART_DISMISSED_KEY) === '1';
  } catch {
    return false;
  }
}

function safeLocalModelSlug(raw: string): string {
  const stripped = raw.trim();
  const asciiPart = stripped
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  const hasNonAscii = Array.from(stripped).some((ch) => (ch.codePointAt(0) ?? 0) > 127);
  if (hasNonAscii) {
    let h = 0x811c9dc5;
    for (let i = 0; i < stripped.length; i += 1) {
      h ^= stripped.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    const hex = h.toString(16).padStart(8, '0').slice(0, 6);
    const prefix = (asciiPart.slice(0, 40) || 'custom').replace(/_+$/g, '');
    return `${prefix}_${hex}`;
  }
  return asciiPart.slice(0, 48) || 'custom';
}

function computeMaxRolloutSteps(trainCfg: TrainConfig): number {
  let maxK = 1;
  for (const s of resolveEffectiveStageSpans(trainCfg)) {
    if (s.steps > maxK) maxK = s.steps;
  }
  return maxK;
}

export function App() {
  const [activeTab, setActiveTab] = useState<StudioTab>('data');
  const [presets, setPresets] = useState<ModelIR[]>(BUILTIN_PRESETS);
  const [savedModels, setSavedModels] = useState<SavedModelRecord[]>(() => loadLocalModelsFallback());
  const [lossPresets, setLossPresets] = useState<LossPresetItem[]>([]);
  const [ir, setIr] = useState<ModelIR>(() => cloneIR(BUILTIN_PRESETS[0]));
  const [irHistory, setIrHistory] = useState<{ past: ModelIR[]; future: ModelIR[] }>({ past: [], future: [] });
  const irHistoryRef = useRef(irHistory);
  irHistoryRef.current = irHistory;
  const [isModelDirty, setIsModelDirty] = useState<boolean>(false);
  const [structureVersion, setStructureVersion] = useState<number>(0);
  const irRef = useRef<ModelIR>(ir);
  irRef.current = ir;
  const [dataset, setDataset] = useState<DatasetConfig>(DEFAULT_DATASET);
  const [trainCfg, setTrainCfg] = useState<TrainConfig>(DEFAULT_TRAIN_CONFIG);
  const [health, setHealth] = useState<HealthInfo>({ online: false });
  const [initialLoaded, setInitialLoaded] = useState<boolean>(false);
  const [quickstartDismissed, setQuickstartDismissed] = useState<boolean>(() => loadQuickstartDismissed());
  const [quickstartManualOpen, setQuickstartManualOpen] = useState<boolean | null>(null);
  const [remoteValidation, setRemoteValidation] = useState<ValidationResult | null>(null);
  const [dataEstimate, setDataEstimate] = useState<DataEstimate | null>(null);
  const [cacheInventory, setCacheInventory] = useState<CacheInventory | null>(null);
  const [dataRevision, setDataRevision] = useState<number>(0);
  const [localPacks, setLocalPacks] = useState<LocalDataPack[]>([]);
  const [activePackId, setActivePackId] = useState<string | null>(null);
  const [savedRuns, setSavedRuns] = useState<SavedRunMeta[]>([]);
  const [verifyFocusRunId, setVerifyFocusRunId] = useState<string | null>(null);
  const [fetchJob, setFetchJob] = useState<FetchJobState>({ status: 'idle', pct: 0, message: '' });
  const [trainBadge, setTrainBadge] = useState<string | null>(null);
  const fetchPollRef = useRef<number | null>(null);

  const batchSize = trainCfg.batch_size;
  const gpuVramBudget = health.gpu_vram_total_gb ?? null;
  const maxRolloutSteps = computeMaxRolloutSteps(trainCfg);

  // Instant client-side shape inference (only re-runs on structural IR, dataset, or VRAM param edits)
  const localValidation = useMemo(() => {
    void structureVersion;
    return validateLocal(irRef.current, dataset, {
      batchSize,
      maxRolloutSteps,
      vramBudgetGb: gpuVramBudget,
    });
  }, [structureVersion, dataset, batchSize, maxRolloutSteps, gpuVramBudget]);
  const remoteFresh =
    remoteValidation !== null &&
    (remoteValidation.estimated_vram_batch_size ?? batchSize) === batchSize &&
    (remoteValidation.estimated_max_rollout_steps ?? maxRolloutSteps) === maxRolloutSteps;
  const validation = remoteFresh ? remoteValidation : localValidation;

  const refreshPacks = useCallback(async () => {
    const [packs, inv] = await Promise.all([listDatasetsRemote(), getDataCacheRemote()]);
    setLocalPacks(packs);
    if (inv) setCacheInventory(inv);
    setDataRevision((r) => r + 1);
    const firstReal = packs.find((p) => p.has_arrays);
    setActivePackId((cur) => (cur && packs.some((p) => p.pack_id === cur) ? cur : firstReal?.pack_id ?? null));
  }, []);

  const handleDeletePack = useCallback(
    async (packId: string): Promise<{ ok: boolean; error?: string }> => {
      const res = await deleteDatasetPackRemote(packId);
      if (res.ok) {
        await refreshPacks();
      }
      return res;
    },
    [refreshPacks]
  );

  const refreshRuns = useCallback(async () => {
    const runs = await listVerifyRunsRemote();
    setSavedRuns(runs);
  }, []);

  const refreshModels = useCallback(async () => {
    const list = await listSavedModelsRemote();
    setSavedModels(list);
  }, []);

  const refreshLosses = useCallback(async () => {
    const list = await listLossesRemote();
    setLossPresets(list);
  }, []);

  const attachFetchPoller = useCallback(
    (jobId: string, initialPct = 2, initialMsg = 'WeatherBench 2 GCS 取得中...', packId?: string | null) => {
      if (fetchPollRef.current) window.clearInterval(fetchPollRef.current);
      setFetchJob({ status: 'fetching', pct: initialPct, message: initialMsg, jobId, packId });
      fetchPollRef.current = window.setInterval(async () => {
        const st = await getFetchStatusRemote(jobId);
        if (!st) return;
        if (st.status === 'done') {
          if (fetchPollRef.current) window.clearInterval(fetchPollRef.current);
          fetchPollRef.current = null;
          setFetchJob({
            status: 'done',
            pct: 100,
            message: st.message || '取得完了',
            jobId,
            packId: st.manifest?.pack_id ?? packId,
          });
          await refreshPacks();
          if (st.manifest?.pack_id) {
            setActivePackId(st.manifest.pack_id);
          }
        } else if (st.status === 'error') {
          if (fetchPollRef.current) window.clearInterval(fetchPollRef.current);
          fetchPollRef.current = null;
          setFetchJob({
            status: 'error',
            pct: st.pct,
            message: st.error ?? '取得中にエラーが発生しました',
            jobId,
            packId,
          });
        } else {
          setFetchJob({
            status: 'fetching',
            pct: st.pct,
            message: st.message,
            jobId,
            packId: st.pack_id ?? packId,
          });
        }
      }, 650);
    },
    [refreshPacks]
  );

  useEffect(() => {
    return () => {
      if (fetchPollRef.current) window.clearInterval(fetchPollRef.current);
    };
  }, []);

  const handleStartFetch = useCallback(async () => {
    if (fetchJob.status === 'fetching') return;
    const isCacheReady = Boolean(dataEstimate?.cache_all_ready);
    setFetchJob({
      status: 'fetching',
      pct: 2,
      message: isCacheReady
        ? 'ローカルキャッシュからパックを組み立てています...'
        : 'WeatherBench 2 GCS 差分取得を開始しています...',
    });

    if (health.online && (health.xarray_available || isCacheReady)) {
      const started = await startRealFetchRemote(dataset);
      if (started?.job_id) {
        attachFetchPoller(
          started.job_id,
          2,
          started.already_running
            ? 'すでに進行中の取得ジョブに再接続しました...'
            : isCacheReady
              ? 'ローカルキャッシュからパックを組み立て中...'
              : 'WeatherBench 2 GCS 差分取得を開始しています...',
          started.pack_id
        );
        return;
      }
      if (started?.error) {
        setFetchJob({ status: 'error', pct: 0, message: started.error });
        return;
      }
    }

    const res = await fetchDemoDataRemote(dataset);
    setFetchJob({
      status: 'done',
      pct: 100,
      message: res?.path ? `デモ構成を保存しました: ${res.path}` : 'オフラインのためシミュレーションモードで動作中',
    });
    await refreshPacks();
  }, [attachFetchPoller, dataEstimate?.cache_all_ready, dataset, fetchJob.status, health.online, health.xarray_available, refreshPacks]);

  // Initial health, presets, saved models, loss presets, active fetch jobs, local ERA5 packs, cache inventory, and saved runs sync
  useEffect(() => {
    let alive = true;
    (async () => {
      const h = await checkHealth();
      if (!alive) return;
      setHealth(h);
      if (h.device?.startsWith('cuda')) {
        setTrainCfg((prev) => (prev.batch_size === 16 ? { ...prev, batch_size: 32 } : prev));
      }
      if (h.online) {
        const [remotePresets, packs, runs, models, losses, activeFetches, inv] = await Promise.all([
          fetchPresets(),
          listDatasetsRemote(),
          listVerifyRunsRemote(),
          listSavedModelsRemote(),
          listLossesRemote(),
          getActiveFetchJobsRemote(),
          getDataCacheRemote(),
        ]);
        if (!alive) return;
        if (remotePresets && remotePresets.length > 0) {
          const initial = cloneIR(remotePresets[0]);
          irRef.current = initial;
          setPresets(remotePresets);
          setIr(initial);
          setIsModelDirty(false);
          setStructureVersion((v) => v + 1);
        }
        setSavedModels(models);
        setLossPresets(losses);
        setLocalPacks(packs);
        if (inv) setCacheInventory(inv);
        const firstReal = packs.find((p) => p.has_arrays);
        if (firstReal) {
          setActivePackId(firstReal.pack_id);
          if (firstReal.config) {
            setDataset((prev) => ({
              ...firstReal.config,
              static_features: resolveStaticFeatures(firstReal.config),
              forcing_features: resolveForcingFeatures(firstReal.config),
              use_static: resolveStaticFeatures(firstReal.config).length > 0,
              use_forcing: resolveForcingFeatures(firstReal.config).length > 0,
              history_steps: prev.history_steps,
            }));
          }
        }
        setSavedRuns(runs);
        if (activeFetches.length > 0) {
          const j = activeFetches[0];
          attachFetchPoller(j.job_id, j.pct, j.message, j.pack_id);
        }
      }
      if (alive) setInitialLoaded(true);
    })();
    return () => {
      alive = false;
    };
  }, [attachFetchPoller]);

  // Debounced backend validation sync (only on structural IR, dataset, or VRAM param changes, not pure layout moves)
  useEffect(() => {
    if (!health.online) {
      setRemoteValidation(null);
      return;
    }
    let cancelled = false;
    const snapshotIr = irRef.current;
    const timer = window.setTimeout(async () => {
      const res = await validateGraphRemote(snapshotIr, dataset, {
        batchSize: trainCfg.batch_size,
        maxRolloutSteps,
        vramBudgetGb: health.gpu_vram_total_gb ?? null,
      });
      if (!cancelled && res) setRemoteValidation(res);
    }, 140);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [health.online, health.gpu_vram_total_gb, structureVersion, dataset, trainCfg.batch_size, maxRolloutSteps]);

  // Debounced data estimate sync (also refreshes after fetch/delete via dataRevision)
  useEffect(() => {
    setDataEstimate(null);
    if (!health.online) {
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      const res = await estimateDataRemote(dataset);
      if (!cancelled && res) setDataEstimate(res);
    }, 140);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [health.online, dataset, dataRevision]);

  const pushIrHistory = useCallback((snapshot: ModelIR) => {
    const h = irHistoryRef.current;
    const nextHist = {
      past: [...h.past.slice(-(MAX_IR_HISTORY - 1)), snapshot],
      future: [] as ModelIR[],
    };
    irHistoryRef.current = nextHist;
    setIrHistory(nextHist);
  }, []);

  const handleChangeIR = useCallback(
    (next: ModelIR, options?: { layoutOnly?: boolean }) => {
      pushIrHistory(cloneIR(irRef.current));
      irRef.current = next;
      setIr(next);
      setIsModelDirty(true);
      if (!options?.layoutOnly) {
        setRemoteValidation(null);
        setStructureVersion((v) => v + 1);
      }
    },
    [pushIrHistory]
  );

  const handleSelectPreset = useCallback(
    (preset: ModelIR) => {
      pushIrHistory(cloneIR(irRef.current));
      irRef.current = preset;
      setRemoteValidation(null);
      setIr(preset);
      setIsModelDirty(false);
      setStructureVersion((v) => v + 1);
    },
    [pushIrHistory]
  );

  const handleUndoIR = useCallback(() => {
    const h = irHistoryRef.current;
    if (h.past.length === 0) return;
    const prevIr = h.past[h.past.length - 1];
    const curSnapshot = cloneIR(irRef.current);
    const nextHist = {
      past: h.past.slice(0, -1),
      future: [curSnapshot, ...h.future].slice(0, MAX_IR_HISTORY),
    };
    irHistoryRef.current = nextHist;
    setIrHistory(nextHist);
    irRef.current = prevIr;
    setIr(prevIr);
    setRemoteValidation(null);
    setStructureVersion((v) => v + 1);
  }, []);

  const handleRedoIR = useCallback(() => {
    const h = irHistoryRef.current;
    if (h.future.length === 0) return;
    const nextIr = h.future[0];
    const curSnapshot = cloneIR(irRef.current);
    const nextHist = {
      past: [...h.past.slice(-(MAX_IR_HISTORY - 1)), curSnapshot],
      future: h.future.slice(1),
    };
    irHistoryRef.current = nextHist;
    setIrHistory(nextHist);
    irRef.current = nextIr;
    setIr(nextIr);
    setRemoteValidation(null);
    setStructureVersion((v) => v + 1);
  }, []);

  const handleDismissQuickstart = useCallback(() => {
    setQuickstartDismissed(true);
    setQuickstartManualOpen(false);
    try {
      window.localStorage.setItem(QUICKSTART_DISMISSED_KEY, '1');
    } catch {
      // ignore storage error
    }
  }, []);

  const handleSaveModel = useCallback(
    async (targetIr: ModelIR, modelId?: string, folder?: string): Promise<boolean> => {
      if (health.online) {
        const saved = await saveModelRemote(targetIr, modelId, folder);
        if (!saved) return false;
        await refreshModels();
        setIsModelDirty(false);
        return true;
      }
      // Offline localStorage fallback
      const slug = safeLocalModelSlug(modelId || targetIr.name || 'custom');
      setSavedModels((prev) => {
        const prevRec = prev.find((m) => m.id === slug);
        const rec: SavedModelRecord = {
          id: slug,
          folder: folder !== undefined ? folder : prevRec?.folder ?? '',
          updated_at: new Date().toISOString(),
          ir: cloneIR(targetIr),
        };
        const next = [rec, ...prev.filter((m) => m.id !== slug)];
        try {
          window.localStorage.setItem(LOCAL_MODELS_KEY, JSON.stringify(next));
        } catch {
          // ignore storage error
        }
        return next;
      });
      setIsModelDirty(false);
      return true;
    },
    [health.online, refreshModels]
  );

  const handlePatchModel = useCallback(
    async (modelId: string, patch: { folder?: string; name?: string; description?: string }): Promise<boolean> => {
      if (health.online) {
        const updated = await patchModelRemote(modelId, patch);
        if (!updated) return false;
        await refreshModels();
        return true;
      }
      setSavedModels((prev) => {
        const next = prev.map((m) => {
          if (m.id !== modelId) return m;
          return {
            ...m,
            folder: patch.folder !== undefined ? patch.folder : m.folder,
            ir: {
              ...m.ir,
              name: patch.name !== undefined ? patch.name : m.ir.name,
              description: patch.description !== undefined ? patch.description : m.ir.description,
            },
          };
        });
        try {
          window.localStorage.setItem(LOCAL_MODELS_KEY, JSON.stringify(next));
        } catch {
          // ignore
        }
        return next;
      });
      return true;
    },
    [health.online, refreshModels]
  );

  const handleDeleteModel = useCallback(
    async (modelId: string): Promise<void> => {
      if (health.online) {
        await deleteModelRemote(modelId);
        await refreshModels();
      } else {
        setSavedModels((prev) => {
          const next = prev.filter((m) => m.id !== modelId);
          try {
            window.localStorage.setItem(LOCAL_MODELS_KEY, JSON.stringify(next));
          } catch {
            // ignore
          }
          return next;
        });
      }
    },
    [health.online, refreshModels]
  );

  const handleSaveLoss = useCallback(
    async (name: string, description: string, cfg: LossConfig): Promise<boolean> => {
      if (!health.online) return false;
      const saved = await saveLossRemote(name, description, cfg);
      if (!saved) return false;
      await refreshLosses();
      return true;
    },
    [health.online, refreshLosses]
  );

  const handleDeleteLoss = useCallback(
    async (lossId: string): Promise<void> => {
      if (!health.online) return;
      await deleteLossRemote(lossId);
      await refreshLosses();
    },
    [health.online, refreshLosses]
  );

  const handleSelectPack = useCallback(
    (pid: string | null) => {
      setActivePackId(pid);
      const found = localPacks.find((p) => p.pack_id === pid);
      if (found?.config) {
        // Sync pack variables, resolution & time range while preserving granular static/forcing selection
        setDataset((prev) => ({
          ...prev,
          variables: found.config.variables,
          resolution: found.resolution_key ?? found.config.resolution ?? '64x32',
          start_year: found.config.start_year,
          end_year: found.config.end_year,
          step_hours: found.config.step_hours,
          train_end_year: found.config.train_end_year,
          val_year: found.config.val_year,
        }));
      }
    },
    [localPacks]
  );

  const handleLoadModelToEditor = useCallback(
    (loadedIr: ModelIR) => {
      pushIrHistory(cloneIR(irRef.current));
      const cloned = cloneIR(loadedIr);
      irRef.current = cloned;
      setRemoteValidation(null);
      setIr(cloned);
      setIsModelDirty(false);
      setStructureVersion((v) => v + 1);
      setActiveTab('editor');
    },
    [pushIrHistory]
  );

  const handleRestoreExperimentToTrain = useCallback((meta: SavedRunMeta) => {
    if (meta.ir) {
      const cloned = cloneIR(meta.ir);
      irRef.current = cloned;
      setRemoteValidation(null);
      setIr(cloned);
      setIsModelDirty(false);
      setStructureVersion((v) => v + 1);
    }
    if (meta.dataset_config) {
      const sFeats = resolveStaticFeatures(meta.dataset_config);
      const fFeats = resolveForcingFeatures(meta.dataset_config);
      setDataset({
        ...meta.dataset_config,
        resolution: meta.dataset_config.resolution ?? '64x32',
        static_features: sFeats,
        forcing_features: fFeats,
        use_static: sFeats.length > 0,
        use_forcing: fFeats.length > 0,
      });
    }
    if (meta.pack_id) {
      setActivePackId(meta.pack_id);
    }
    if (meta.train_config) {
      const tc = meta.train_config;
      let restoredLoss: LossConfig = tc.loss_config
        ? { ...DEFAULT_LOSS_CONFIG, ...tc.loss_config }
        : { ...DEFAULT_LOSS_CONFIG };
      if (!tc.loss_config) {
        if (tc.loss_type === 'mse') restoredLoss = { ...DEFAULT_LOSS_CONFIG, mse_weight: 1, spectral_weight: 0 };
        else if (tc.loss_type === 'mae') restoredLoss = { ...DEFAULT_LOSS_CONFIG, mse_weight: 0, mae_weight: 1, spectral_weight: 0 };
        else if (tc.loss_type === 'mse_spectral') restoredLoss = { ...DEFAULT_LOSS_CONFIG, mse_weight: 1, spectral_weight: 0.15, spectral_band: 'synoptic' };
        else if (tc.loss_type === 'huber') restoredLoss = { ...DEFAULT_LOSS_CONFIG, mse_weight: 0, huber_weight: 1, huber_delta: 1, spectral_weight: 0 };
      }
      setTrainCfg({
        ...DEFAULT_TRAIN_CONFIG,
        ...tc,
        lr_schedule: resolveLRScheduleConfig(tc.lr_schedule),
        weight_decay: tc.weight_decay ?? 1e-4,
        grad_clip: tc.grad_clip ?? 1.0,
        loss_config: restoredLoss,
        run_name: meta.run_name ?? tc.run_name ?? '',
        run_note: meta.run_note ?? tc.run_note ?? '',
        folder: meta.folder ?? tc.folder ?? '',
      });
    }
    setActiveTab('train');
  }, []);

  const fetchBadge = fetchJob.status === 'fetching' ? `取得中 ${fetchJob.pct}%` : null;
  const hasRealDataPack = localPacks.some((p) => p.has_arrays);
  const autoQuickstart = initialLoaded && !quickstartDismissed && savedRuns.length === 0;
  const showQuickstart = quickstartManualOpen !== null ? quickstartManualOpen : autoQuickstart;

  const handleToggleQuickstart = () => {
    if (showQuickstart) {
      handleDismissQuickstart();
    } else {
      setQuickstartManualOpen(true);
    }
  };

  return (
    <div className="app-shell">
      <TopNav
        activeTab={activeTab}
        onTabChange={setActiveTab}
        modelName={ir.name}
        variables={dataset.variables}
        resolution={dataset.resolution}
        totalParams={validation.total_params}
        health={health}
        savedRunsCount={savedRuns.length}
        fetchBadge={fetchBadge}
        trainBadge={trainBadge}
        quickstartOpen={showQuickstart}
        onToggleQuickstart={handleToggleQuickstart}
      />

      {showQuickstart && (
        <QuickstartBanner
          activeTab={activeTab}
          hasDataPack={hasRealDataPack}
          hasRuns={savedRuns.length > 0}
          isFetching={fetchJob.status === 'fetching'}
          fetchPct={fetchJob.pct}
          onGoTab={setActiveTab}
          onQuickFetch={handleStartFetch}
          onDismiss={handleDismissQuickstart}
        />
      )}

      <div className="workspace-body">
        {activeTab === 'data' && (
          <DataStudio
            dataset={dataset}
            onChange={(next) => {
              setDataEstimate(null);
              setRemoteValidation(null);
              setDataset(next);
            }}
            estimate={dataEstimate}
            health={health}
            localPacks={localPacks}
            cacheInventory={cacheInventory}
            activePackId={activePackId}
            onSelectPack={handleSelectPack}
            onDeletePack={handleDeletePack}
            fetchJob={fetchJob}
            onStartFetch={handleStartFetch}
          />
        )}
        {activeTab === 'editor' && (
          <ModelEditor
            ir={ir}
            presets={presets}
            savedModels={savedModels}
            isDirty={isModelDirty}
            dataset={dataset}
            validation={validation}
            health={health}
            canUndo={irHistory.past.length > 0}
            canRedo={irHistory.future.length > 0}
            onUndo={handleUndoIR}
            onRedo={handleRedoIR}
            onChangeIR={handleChangeIR}
            onSelectPreset={handleSelectPreset}
            onSaveModel={handleSaveModel}
            onPatchModel={handlePatchModel}
            onDeleteModel={handleDeleteModel}
          />
        )}
        {/* Keep TrainForecastLab mounted while hidden so active SSE training streams never drop on tab switch */}
        <div
          style={{
            display: activeTab === 'train' ? 'flex' : 'none',
            flex: 1,
            minHeight: 0,
            flexDirection: 'column',
          }}
        >
          <TrainForecastLab
            ir={ir}
            presets={presets}
            savedModels={savedModels}
            isModelDirty={isModelDirty}
            dataset={dataset}
            validation={validation}
            health={health}
            localPacks={localPacks}
            activePackId={activePackId}
            trainCfg={trainCfg}
            lossPresets={lossPresets}
            onChangeIR={handleChangeIR}
            onSelectModel={handleSelectPreset}
            onChangeTrainCfg={setTrainCfg}
            onSaveLoss={handleSaveLoss}
            onDeleteLoss={handleDeleteLoss}
            onSelectPack={handleSelectPack}
            onRunCompleted={(runId) => {
              setVerifyFocusRunId(runId);
              refreshRuns();
            }}
            onOpenVerification={(runId) => {
              if (runId) setVerifyFocusRunId(runId);
              refreshRuns();
              setActiveTab('verify');
            }}
            onOpenEditor={() => setActiveTab('editor')}
            onOpenData={() => setActiveTab('data')}
            onTrainingBadgeChange={setTrainBadge}
          />
        </div>
        {activeTab === 'verify' && (
          <VerificationLab
            runs={savedRuns}
            initialRunId={verifyFocusRunId}
            onRefreshRuns={refreshRuns}
            onGoTrain={() => setActiveTab('train')}
            onLoadModelToEditor={handleLoadModelToEditor}
            onRestoreExperimentToTrain={handleRestoreExperimentToTrain}
            onSaveRunModelAsPreset={handleSaveModel}
          />
        )}
      </div>
    </div>
  );
}

export default App;
