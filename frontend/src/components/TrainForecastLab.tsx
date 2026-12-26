import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  Bookmark,
  Database,
  Minus,
  Plus,
  Sliders,
  Square,
  Trash2,
  Zap,
} from 'lucide-react';
import {
  getActiveTrainingRemote,
  startTrainingRemote,
  stopTrainingRemote,
  subscribeTrainingSSE,
  type ActiveTrainingSnapshot,
} from '../api/client';
import { applyRecommendedPatchSize } from '../engine/graphValidator';
import { cloneIR } from '../engine/presets';
import {
  buildLossStageMarkers,
  countForcingChannels,
  countStaticChannels,
  DEFAULT_LOSS_CONFIG,
  defaultRolloutSchedule,
  FORCING_FEATURE_OPTIONS,
  getResolutionSpec,
  resolveForcingFeatures,
  resolveStaticFeatures,
  STATIC_FEATURE_OPTIONS,
  getWeatherVarMeta,
  summarizeLossConfig,
  type DatasetConfig,
  type HealthInfo,
  type LeadMetrics,
  type LocalDataPack,
  type LossConfig,
  type LossPoint,
  type LossPresetItem,
  type ModelIR,
  type RolloutStage,
  type SavedModelRecord,
  type SavedRunSnapshot,
  type TrainConfig,
  type ValidationResult,
} from '../types/modelIr';
import {
  buildLRChartSeriesPoints,
  computeScheduledLR,
  formatLRCompact,
  resolveEffectiveStageSpans,
  resolveLRScheduleConfig,
  shortScheduleBadge,
} from '../engine/lrSchedule';
import { HelpTip, TermTip } from './HelpTip';
import { LossDesigner } from './LossDesigner';
import { LineChart } from './MetricChart';
import { TrainAdvancedSettings } from './TrainAdvancedSettings';

interface TrainForecastLabProps {
  ir: ModelIR;
  presets: ModelIR[];
  savedModels: SavedModelRecord[];
  isModelDirty: boolean;
  dataset: DatasetConfig;
  validation: ValidationResult;
  health: HealthInfo;
  localPacks: LocalDataPack[];
  activePackId: string | null;
  trainCfg: TrainConfig;
  lossPresets: LossPresetItem[];
  onChangeIR?: (next: ModelIR) => void;
  onSelectModel?: (next: ModelIR) => void;
  onChangeTrainCfg: (next: TrainConfig) => void;
  onSaveLoss: (name: string, desc: string, cfg: LossConfig) => Promise<boolean>;
  onDeleteLoss: (lossId: string) => Promise<void>;
  onSelectPack: (packId: string | null) => void;
  onRunCompleted: (runId: string) => void;
  onOpenVerification: (runId?: string) => void;
  onOpenEditor: () => void;
  onOpenData: () => void;
  onTrainingBadgeChange?: (badge: string | null) => void;
}

function buildLocalMetrics(
  val: ValidationResult,
  ds: DatasetConfig,
  train: TrainConfig,
  progress: number
): { metrics: LeadMetrics; profile: { skillFactor: number; blurFactor: number; seamPenalty: number; unstablePostLn: boolean } } {
  const isPostLn = val.ln_style === 'post';
  const isDirect = val.head_mode === 'direct' || !val.has_global_skip;
  const hasZeroPad = val.pad_modes.includes('zero');
  const hasCylOnly = val.pad_modes.includes('cylindrical') && !val.pad_modes.includes('spherical');
  const lcfg = train.loss_config ?? DEFAULT_LOSS_CONFIG;
  let sf = 1.0;
  if (ds.variables.includes('T850')) sf -= 0.08;
  if (ds.variables.includes('U500') && ds.variables.includes('V500')) sf -= 0.11;
  if (ds.history_steps === 2) sf -= 0.07;
  if (countStaticChannels(ds) > 0) sf -= 0.02;
  if (resolveForcingFeatures(ds).includes('toa_solar')) sf -= 0.015;
  if (ds.variables.length >= 5) sf -= 0.03;
  if (train.rollout_curriculum) sf -= 0.08;
  if (lcfg.spectral_weight > 0 || lcfg.gradient_weight > 0) sf -= 0.04;
  else if (lcfg.huber_weight > 0) sf -= 0.01;
  if (isPostLn) sf += 0.18;
  if (isDirect) sf += 0.34;
  if (hasZeroPad) sf += 0.14;
  else if (hasCylOnly) sf += 0.03;
  sf = Math.max(0.58, Math.min(1.65, sf));

  const antiBlur = lcfg.spectral_weight > 0 || lcfg.gradient_weight > 0 || lcfg.activity_weight > 0;
  const bf = Math.max(
    0.35,
    Math.min(1.15, 1 - (antiBlur ? 0.28 : 0) - (train.rollout_curriculum ? 0.16 : 0) + (isDirect ? 0.15 : 0))
  );
  const seam = hasZeroPad ? 0.85 : hasCylOnly ? 0.18 : 0;
  const conv = 1 - Math.exp(-3.4 * Math.max(0.03, progress));
  const leadHours = Array.from({ length: 20 }, (_, i) => (i + 1) * 6);
  const persistenceRmse = leadHours.map((h) => Number((22 + 48 * (1 - Math.exp(-h / 42)) + 0.38 * h).toFixed(1)));
  const climatologyRmse = leadHours.map(() => 104);
  const persistenceAcc = leadHours.map((h) => Number(Math.max(0.08, Math.exp(-h / 54)).toFixed(3)));
  const modelRmse = leadHours.map((h) => {
    const t = h / 24;
    const base = 11.5 * sf * (1 + 0.98 * Math.pow(t, 1.18));
    return Number(Math.min(160, Math.max(7, base + (92 - base) * (1 - conv))).toFixed(1));
  });
  const modelAcc = modelRmse.map((r) => Number(Math.max(-0.1, Math.min(0.985, 1 - 0.5 * Math.pow(r / 84, 2))).toFixed(3)));
  const wavenumbers = Array.from({ length: 31 }, (_, i) => i + 1);
  const truthSpectrum = wavenumbers.map((k) => Number((1e5 * Math.pow(k, -2.55) * (k <= 12 ? 1 : Math.exp(-(k - 12) / 14))).toFixed(2)));
  const predSpectrum = wavenumbers.map((k, idx) => {
    let damp = Math.exp(-Math.pow(k / 13.5, 1.7) * bf) * (0.45 + 0.55 * conv);
    if (seam > 0.5 && k > 18) damp += 0.18 * seam * (k / 31);
    return Number((truthSpectrum[idx] * Math.max(0.03, damp)).toFixed(2));
  });

  return {
    metrics: {
      lead_hours: leadHours,
      model_rmse: modelRmse,
      persistence_rmse: persistenceRmse,
      climatology_rmse: climatologyRmse,
      model_acc: modelAcc,
      persistence_acc: persistenceAcc,
      wavenumbers,
      truth_spectrum: truthSpectrum,
      pred_spectrum: predSpectrum,
      seam_penalty: seam,
      blur_factor: Number(bf.toFixed(2)),
    },
    profile: { skillFactor: sf, blurFactor: bf, seamPenalty: seam, unstablePostLn: isPostLn },
  };
}

export function TrainForecastLab({
  ir,
  presets,
  savedModels,
  isModelDirty,
  dataset,
  validation,
  health,
  localPacks,
  activePackId,
  trainCfg,
  lossPresets,
  onChangeTrainCfg,
  onSaveLoss,
  onDeleteLoss,
  onSelectPack,
  onRunCompleted,
  onOpenVerification,
  onOpenEditor,
  onOpenData,
  onChangeIR,
  onSelectModel,
  onTrainingBadgeChange,
}: TrainForecastLabProps) {
  const setTrainCfg = onChangeTrainCfg;
  const realPacks = localPacks.filter((p) => p.has_arrays);
  const selectedPack = realPacks.find((p) => p.pack_id === activePackId) ?? null;
  const canRealTrain = Boolean(health.online && health.torch_available && selectedPack);
  const activeLossCfg = trainCfg.loss_config ?? DEFAULT_LOSS_CONFIG;
  const activeLossSummary = summarizeLossConfig(activeLossCfg, trainCfg.loss_type);

  const [isRunning, setIsRunning] = useState(false);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [activeTotalEpochs, setActiveTotalEpochs] = useState<number>(trainCfg.epochs);
  const [lastCompletedRealRunId, setLastCompletedRealRunId] = useState<string | null>(null);
  const [runModeLabel, setRunModeLabel] = useState<string>('sim');
  const [statusMessage, setStatusMessage] = useState<string>('');
  const [statusLevel, setStatusLevel] = useState<'info' | 'warn' | 'error'>('info');
  const [errorMessage, setErrorMessage] = useState<string>('');
  const [oomNotice, setOomNotice] = useState<string>('');
  const [liveProgress, setLiveProgress] = useState<{
    epoch: number;
    batch: number;
    totalBatches: number;
    phase: string;
    batchLoss?: number;
    elapsedSec?: number;
    progressFrac: number;
  } | null>(null);
  const [epoch, setEpoch] = useState(0);
  const [stage, setStage] = useState('待機中');
  const [lossHistory, setLossHistory] = useState<LossPoint[]>([]);
  const [perfSummary, setPerfSummary] = useState<{
    data_residency?: string;
    amp_mode?: string;
    gpu_name?: string | null;
    effective_batch_size?: number;
    epoch_sec?: number;
    samples_per_sec?: number;
    current_lr?: number;
  } | null>(null);
  const [lossChartTab, setLossChartTab] = useState<'loss' | 'lr'>('loss');
  const [lrDraft, setLrDraft] = useState<string | null>(null);

  const displayTotalEpochs = isRunning ? activeTotalEpochs : trainCfg.epochs;

  useEffect(() => {
    if (!onTrainingBadgeChange) return;
    if (isRunning) {
      if (liveProgress && liveProgress.phase === 'train' && liveProgress.totalBatches > 0) {
        onTrainingBadgeChange(
          `学習中 E${liveProgress.epoch}/${displayTotalEpochs} (${liveProgress.batch}/${liveProgress.totalBatches})`
        );
      } else {
        onTrainingBadgeChange(`学習中 ${epoch}/${displayTotalEpochs}`);
      }
    } else {
      onTrainingBadgeChange(null);
    }
  }, [isRunning, epoch, displayTotalEpochs, liveProgress, onTrainingBadgeChange]);

  const initialCalc = useMemo(
    () => buildLocalMetrics(validation, dataset, trainCfg, 1.0),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  );
  const [metrics, setMetrics] = useState<LeadMetrics>(initialCalc.metrics);
  const [runA, setRunA] = useState<SavedRunSnapshot | null>(null);

  const [chartTab, setChartTab] = useState<'rmse' | 'acc' | 'spec'>('rmse');
  const [lossLogScale, setLossLogScale] = useState<boolean>(false);
  const [lossViewMode, setLossViewMode] = useState<'both' | 'kstep' | '1step'>('both');

  const cleanupRef = useRef<(() => void) | null>(null);
  const didCheckActiveRef = useRef(false);
  const onRunCompletedRef = useRef(onRunCompleted);
  useEffect(() => {
    onRunCompletedRef.current = onRunCompleted;
  }, [onRunCompleted]);

  useEffect(() => {
    return () => {
      cleanupRef.current?.();
    };
  }, []);

  const startLocalFallback = () => {
    const spans = resolveEffectiveStageSpans(trainCfg);
    const total = Math.max(1, Math.min(60, spans.reduce((acc, s) => acc + s.epochs, 0)));
    const lrCfg = resolveLRScheduleConfig(trainCfg.lr_schedule);
    setActiveTotalEpochs(total);
    setRunModeLabel('sim');
    setLossHistory([]);
    let cur = 0;
    const simBatches = 20;
    const timer = window.setInterval(() => {
      cur += 1;
      const prog = cur / total;
      const { metrics: m, profile } = buildLocalMetrics(validation, dataset, trainCfg, prog);
      setMetrics(m);
      setEpoch(cur);
      const activeSpan = spans.find((s) => s.start_ep <= cur - 1 && cur - 1 < s.end_ep) ?? spans[spans.length - 1];
      const kRoll = activeSpan?.steps ?? (!trainCfg.rollout_curriculum || prog < 0.52 ? 1 : prog < 0.8 ? 2 : 4);
      const stg = `${kRoll}-step (${kRoll * dataset.step_hours}h)`;
      const lrStart = Number(computeScheduledLR(trainCfg.learning_rate, lrCfg, spans, cur, 0, simBatches).toPrecision(6));
      const lrEnd = Number(computeScheduledLR(trainCfg.learning_rate, lrCfg, spans, cur, simBatches - 1, simBatches).toPrecision(6));
      setStage(stg);
      setPerfSummary((prev) => ({ ...prev, current_lr: lrEnd }));
      const spike = profile.unstablePostLn && cur <= Math.max(4, total / 3) ? 0.28 * Math.abs(Math.sin(cur * 1.9)) : 0;
      const t1 = Number((0.095 * profile.skillFactor + 0.92 * Math.exp(-3.6 * prog) + spike).toFixed(4));
      const v1 = Number((0.118 * profile.skillFactor + 0.96 * Math.exp(-3.1 * prog) + spike * 1.25).toFixed(4));
      const mult = kRoll === 1 ? 1 : 1 + 0.25 * (kRoll - 1);
      setLossHistory((prev) => [
        ...prev,
        {
          epoch: cur,
          rollout_steps: kRoll,
          train: Number((t1 * mult).toFixed(4)),
          val: Number((v1 * mult).toFixed(4)),
          train1Step: t1,
          val1Step: v1,
          stage: stg,
          lr: lrEnd,
          lrStart,
          rmse72: m.model_rmse[11],
          acc72: m.model_acc[11],
        },
      ]);
      if (cur >= total) {
        window.clearInterval(timer);
        setIsRunning(false);
      }
    }, 150);
    cleanupRef.current = () => window.clearInterval(timer);
  };

  const attachToStream = useCallback(
    (runId: string, mode: string, after = 0, onFallbackSim?: () => void) => {
      cleanupRef.current?.();
      let streamTotalEpochs = 1;
      const stop = subscribeTrainingSSE(
        runId,
        (ev) => {
          if (ev.type === 'start' && ev.total_epochs) {
            streamTotalEpochs = ev.total_epochs;
            setActiveTotalEpochs(ev.total_epochs);
            setErrorMessage('');
            setStatusLevel('info');
            if (ev.device) setStage(`モデル初期化 (${ev.device})`);
            setPerfSummary({
              data_residency: ev.data_residency,
              amp_mode: ev.amp_mode,
              gpu_name: ev.gpu_name,
            });
          } else if (ev.type === 'progress') {
            if (ev.total_epochs) {
              streamTotalEpochs = ev.total_epochs;
              setActiveTotalEpochs(ev.total_epochs);
            }
            if (ev.stage) setStage(ev.stage);
            const curEp = ev.epoch ?? 1;
            const totEp = ev.total_epochs ?? streamTotalEpochs;
            const frac =
              ev.progress !== undefined
                ? ev.progress
                : ((Math.max(0, curEp - 1) +
                    (ev.total_batches ? Math.min(1, (ev.batch ?? 0) / Math.max(1, ev.total_batches)) : 0)) /
                    Math.max(1, totEp));
            setLiveProgress({
              epoch: curEp,
              batch: ev.batch ?? 0,
              totalBatches: ev.total_batches ?? 0,
              phase: ev.phase ?? 'train',
              batchLoss: ev.batch_loss,
              elapsedSec: ev.elapsed_sec,
              progressFrac: frac,
            });
            if (ev.effective_batch_size !== undefined || ev.samples_per_sec !== undefined || ev.lr !== undefined) {
              setPerfSummary((prev) => ({
                ...prev,
                effective_batch_size: ev.effective_batch_size ?? prev?.effective_batch_size,
                samples_per_sec: ev.samples_per_sec ?? prev?.samples_per_sec,
                current_lr: ev.lr ?? prev?.current_lr,
              }));
            }
          } else if (ev.type === 'epoch' && ev.epoch && ev.metrics) {
            setEpoch(ev.epoch);
            const totEp = ev.total_epochs ?? streamTotalEpochs;
            if (ev.total_epochs) {
              streamTotalEpochs = ev.total_epochs;
              setActiveTotalEpochs(ev.total_epochs);
            }
            if (ev.stage) setStage(ev.stage);
            setLiveProgress({
              epoch: ev.epoch,
              batch: 0,
              totalBatches: 0,
              phase: 'epoch_done',
              progressFrac: Math.min(1, ev.epoch / Math.max(1, totEp)),
            });
            setMetrics(ev.metrics);
            if (ev.data_residency || ev.amp_mode || ev.epoch_sec !== undefined || ev.lr !== undefined) {
              setPerfSummary((prev) => ({
                ...prev,
                data_residency: ev.data_residency ?? prev?.data_residency,
                amp_mode: ev.amp_mode ?? prev?.amp_mode,
                effective_batch_size: ev.effective_batch_size ?? prev?.effective_batch_size,
                epoch_sec: ev.epoch_sec ?? prev?.epoch_sec,
                samples_per_sec: ev.samples_per_sec ?? prev?.samples_per_sec,
                current_lr: ev.lr ?? prev?.current_lr,
              }));
            }
            const pt: LossPoint = {
              epoch: ev.epoch,
              rollout_steps: ev.rollout_steps,
              train: ev.train_loss ?? 0,
              val: ev.val_loss ?? 0,
              train1Step: ev.train_loss_1step,
              val1Step: ev.val_loss_1step,
              stage: ev.stage ?? '',
              lr: ev.lr,
              lrStart: ev.lr_start,
              rmse72: ev.rmse_72h ?? 0,
              acc72: ev.acc_72h ?? 0,
              epoch_sec: ev.epoch_sec,
              samples_per_sec: ev.samples_per_sec,
            };
            setLossHistory((prev) => {
              const idx = prev.findIndex((p) => p.epoch === pt.epoch);
              if (idx >= 0) {
                const next = [...prev];
                next[idx] = pt;
                return next;
              }
              return [...prev, pt];
            });
          } else if (ev.type === 'status' && ev.message) {
            setStatusMessage(ev.message);
            setStatusLevel(ev.level ?? 'info');
            if (ev.oom_notice) setOomNotice(ev.oom_notice);
            if (ev.effective_batch_size !== undefined) {
              setPerfSummary((prev) => ({
                ...prev,
                effective_batch_size: ev.effective_batch_size,
              }));
            }
          } else if (ev.type === 'done') {
            if (ev.metrics) setMetrics(ev.metrics);
            if (ev.data_residency || ev.amp_mode || ev.gpu_name) {
              setPerfSummary((prev) => ({
                ...prev,
                data_residency: ev.data_residency ?? prev?.data_residency,
                amp_mode: ev.amp_mode ?? prev?.amp_mode,
                gpu_name: ev.gpu_name ?? prev?.gpu_name,
              }));
            }
            setIsRunning(false);
            setLiveProgress(null);
            setErrorMessage('');
            setStatusLevel('info');
            setStage('完了');
            setStatusMessage(
              ev.mode === 'real-pytorch'
                ? `学習・フル検証完了 (${ev.duration_sec ?? ''}s) — Run '${ev.run_id}' を保存しました。`
                : 'シミュレーション完了'
            );
            if (ev.mode === 'real-pytorch' && ev.run_id) {
              setLastCompletedRealRunId(ev.run_id);
              onRunCompletedRef.current(ev.run_id);
            }
          } else if (ev.type === 'error') {
            setIsRunning(false);
            setLiveProgress(null);
            setStage('エラー停止');
            setStatusLevel('error');
            setErrorMessage(ev.message ?? '学習に失敗しました');
            setStatusMessage('');
          }
        },
        () => {
          if (mode !== 'real-pytorch' && onFallbackSim) {
            onFallbackSim();
          } else {
            setIsRunning(false);
            setLiveProgress(null);
            setStage('接続中断');
            setStatusLevel('warn');
            setStatusMessage('SSE 接続が中断されました（学習はバックエンドで継続中の可能性があります。再読み込みで再接続できます）。');
          }
        },
        after
      );
      cleanupRef.current = stop;
    },
    []
  );

  const reattachActiveJob = useCallback(
    (snap: ActiveTrainingSnapshot, prefixMsg?: string) => {
      setIsRunning(true);
      setActiveRunId(snap.run_id);
      setRunModeLabel('real-pytorch');
      setEpoch(snap.epoch);
      setActiveTotalEpochs(snap.total_epochs);
      setStage(snap.stage || `学習実行中 (${snap.device || 'cpu'})`);
      setErrorMessage('');
      setStatusLevel(snap.status_level ?? 'info');
      setOomNotice(snap.oom_notice ?? '');
      if (snap.phase && snap.phase !== 'init') {
        const curEp = Math.max(1, snap.epoch || 1);
        const totB = snap.total_batches ?? 0;
        const b = snap.batch ?? 0;
        const frac =
          (Math.max(0, curEp - 1) + (totB > 0 ? Math.min(1, b / totB) * 0.9 : 0)) /
          Math.max(1, snap.total_epochs);
        setLiveProgress({
          epoch: curEp,
          batch: b,
          totalBatches: totB,
          phase: snap.phase,
          batchLoss: snap.batch_loss ?? undefined,
          progressFrac: frac,
        });
      }
      if (snap.data_residency || snap.amp_mode || snap.gpu_name || snap.epoch_sec !== undefined || snap.current_lr != null) {
        setPerfSummary({
          data_residency: snap.data_residency,
          amp_mode: snap.amp_mode,
          gpu_name: snap.gpu_name,
          effective_batch_size: snap.effective_batch_size,
          epoch_sec: snap.epoch_sec,
          samples_per_sec: snap.samples_per_sec,
          current_lr: snap.current_lr ?? undefined,
        });
      }
      setLossHistory(
        snap.loss_history.map((p) => ({
          epoch: p.epoch,
          rollout_steps: p.rollout_steps,
          train: p.train_loss,
          val: p.val_loss,
          train1Step: p.train_loss_1step,
          val1Step: p.val_loss_1step,
          stage: p.stage,
          lr: p.lr,
          lrStart: p.lr_start,
          rmse72: p.rmse_72h ?? 0,
          acc72: p.acc_72h ?? 0,
          epoch_sec: p.epoch_sec,
          samples_per_sec: p.samples_per_sec,
        }))
      );
      if (snap.metrics) {
        setMetrics(snap.metrics);
      }
      setStatusMessage(
        prefixMsg ||
          snap.status_message ||
          `実行中の学習ジョブ '${snap.run_id}' (${snap.model_name}) に自動再接続しました。`
      );
      attachToStream(snap.run_id, 'real-pytorch', snap.event_cursor);
    },
    [attachToStream]
  );

  // Auto-reattach to any running backend PyTorch training job after page reload
  useEffect(() => {
    if (!health.online || didCheckActiveRef.current) return;
    didCheckActiveRef.current = true;
    let alive = true;
    getActiveTrainingRemote().then((snap) => {
      if (!alive || !snap) return;
      reattachActiveJob(snap);
    });
    return () => {
      alive = false;
    };
  }, [health.online, reattachActiveJob]);

  const handleStartTrain = async () => {
    cleanupRef.current?.();
    if (!validation.valid) return;
    setIsRunning(true);
    setLossHistory([]);
    setEpoch(0);
    setActiveTotalEpochs(trainCfg.epochs);
    setStatusMessage('');
    setStatusLevel('info');
    setErrorMessage('');
    setOomNotice('');
    setLiveProgress(null);

    const reqMode = canRealTrain ? 'real' : 'sim';
    const started = await startTrainingRemote(ir, dataset, trainCfg, canRealTrain ? activePackId : null, reqMode);
    if (!started) {
      startLocalFallback();
      return;
    }
    if ('error' in started) {
      if (started.conflict) {
        const snap = await getActiveTrainingRemote();
        if (snap) {
          reattachActiveJob(snap, `${started.error} 実行中ジョブへ再接続しました。`);
          return;
        }
      }
      setIsRunning(false);
      setStage('開始エラー');
      setStatusLevel('error');
      setErrorMessage(started.error);
      return;
    }

    setActiveRunId(started.run_id);
    setRunModeLabel(started.mode);
    setStage(started.mode === 'real-pytorch' ? `モデル初期化 (${started.device ?? 'cpu'})` : '開始中...');
    attachToStream(started.run_id, started.mode, 0, startLocalFallback);
  };

  const handleStop = async () => {
    if (activeRunId && runModeLabel === 'real-pytorch') {
      await stopTrainingRemote(activeRunId);
      setStatusLevel('warn');
      setStatusMessage('停止要求を送信しました（現在のバッチ完了後に停止処理へ移行します）...');
    } else {
      cleanupRef.current?.();
      setIsRunning(false);
      setLiveProgress(null);
    }
  };

  const handlePinRunA = () => {
    setRunA({
      label: `Run A (${ir.name}, ${validation.ln_style.toUpperCase()})`,
      modelName: ir.name,
      params: validation.total_params,
      lnStyle: validation.ln_style,
      padModes: validation.pad_modes,
      headMode: validation.head_mode,
      variables: dataset.variables,
      lossType: trainCfg.loss_type,
      metrics,
    });
  };

  const idx72 = Math.min(11, metrics.model_rmse.length - 1);
  const rmse72 = metrics.model_rmse[idx72] ?? 0;
  const pers72 = metrics.persistence_rmse[idx72] ?? 1;
  const acc72 = metrics.model_acc[idx72] ?? 0;
  const marginPct = Math.round(((pers72 - rmse72) / pers72) * 100);

  const activeStaticKeys = resolveStaticFeatures(dataset);
  const activeForcingKeys = resolveForcingFeatures(dataset);
  const activeVars = selectedPack?.variables ?? dataset.variables;
  const varMeta = getWeatherVarMeta(activeVars[0] ?? 'Z500');
  const activeStepHours = selectedPack?.config?.step_hours ?? dataset.step_hours ?? 6;
  const activeRes = getResolutionSpec(selectedPack?.resolution_key ?? dataset.resolution);
  const vitPatchDiag = validation.warnings.find(
    (d) => d.code === 'VIT_TOKEN_EXPLOSION' || d.code === 'VIT_PATCH_RECOMMEND',
  );
  const vramDiag = validation.warnings.find(
    (d) =>
      d.code === 'VRAM_ROLLOUT_IMPOSSIBLE' ||
      d.code === 'HIGH_VRAM_RISK' ||
      d.code === 'ROLLOUT_VRAM_CAUTION',
  );
  const totalInCh =
    activeVars.length * dataset.history_steps +
    countStaticChannels(dataset) +
    countForcingChannels(dataset);

  const packVarMismatch = Boolean(
    selectedPack &&
      selectedPack.variables.join(',') !== dataset.variables.join(',')
  );

  return (
    <div className="train-layout">
      <aside className="train-rail">
        {/* Experiment Recipe Card: explicitly links Model + Dataset + Active Features */}
        <div className="recipe-card">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, flexWrap: 'wrap' }}>
            <h2 className="section-title">実験レシピ（紐づけ確認）</h2>
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <span className="domain-chip domain-Grid mono" style={{ fontSize: 10 }}>
                {activeRes.shortLabel}
              </span>
              <TermTip
                title="総入力チャンネル数 (C_in)"
                tip="予報変数 × 入力履歴ステップ + Static 静的場 + Forcing 既知強制力 の合計チャンネル数です。Data Studio で変数や特徴量を切り替えると自動更新されます。"
                align="right"
              >
                <span className="mono" style={{ fontSize: 10, color: 'var(--cobalt)' }}>C_in={totalInCh}ch</span>
              </TermTip>
            </div>
          </div>

          <div className="recipe-row" style={{ alignItems: 'flex-start' }}>
            <div style={{ minWidth: 0, flex: 1, display: 'flex', flexDirection: 'column', gap: 4 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 5 }}>
                <span className="recipe-label">使用モデル</span>
                <span className={`sev-badge ${isModelDirty ? 'sev-warn' : 'sev-ok'}`} style={{ fontSize: 9, padding: '0 4px' }}>
                  {isModelDirty ? '未保存変更' : '保存済'}
                </span>
              </div>
              {(() => {
                const matchedSaved = !isModelDirty ? savedModels.find((m) => m.ir.name === ir.name) : undefined;
                const matchedPreset = !isModelDirty && !matchedSaved ? presets.find((p) => p.name === ir.name) : undefined;
                const selectVal = matchedSaved
                  ? `saved:${matchedSaved.id}`
                  : matchedPreset
                    ? `preset:${matchedPreset.name}`
                    : '__current__';
                return (
                  <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
                    <select
                      id="train-model-select"
                      className="select mono"
                      style={{ fontSize: 11, padding: '4px 6px', flex: 1, minWidth: 0 }}
                      value={selectVal}
                      disabled={isRunning || !onSelectModel}
                      onChange={(e) => {
                        const v = e.target.value;
                        if (!onSelectModel || v === '__current__') return;
                        if (v.startsWith('saved:')) {
                          const id = v.slice('saved:'.length);
                          const rec = savedModels.find((m) => m.id === id);
                          if (rec) onSelectModel(cloneIR(rec.ir));
                        } else if (v.startsWith('preset:')) {
                          const name = v.slice('preset:'.length);
                          const p = presets.find((x) => x.name === name);
                          if (p) onSelectModel(cloneIR(p));
                        }
                      }}
                    >
                      {selectVal === '__current__' && (
                        <option value="__current__">[編集中] {ir.name}</option>
                      )}
                      {savedModels.length > 0 && (
                        <optgroup label="マイモデル（保存済み）">
                          {savedModels.map((m) => (
                            <option key={m.id} value={`saved:${m.id}`}>
                              {m.folder ? `[${m.folder}] ` : '★ '}
                              {m.ir.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      <optgroup label="組み込みモデル">
                        {presets.map((p) => (
                          <option key={p.name} value={`preset:${p.name}`}>
                            {p.name}
                          </option>
                        ))}
                      </optgroup>
                    </select>
                    <button
                      type="button"
                      className="btn btn-sm"
                      style={{ flexShrink: 0 }}
                      onClick={onOpenEditor}
                      title="Model Editor でこのモデルを編集"
                    >
                      <Sliders size={11} />
                    </button>
                  </div>
                );
              })()}
              <div className="mono" style={{ fontSize: 10, color: 'var(--ink-muted)' }}>
                {(validation.total_params / 1e3).toFixed(1)}K · LN:{validation.ln_style} · {validation.head_mode}
              </div>
            </div>
          </div>

          <div className="recipe-row">
            <div style={{ minWidth: 0, flex: 1 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                <span className="recipe-label" style={{ marginBottom: 0 }}>入力変数（予報変数）</span>
                <span className="mono" style={{ fontSize: 9.5, color: 'var(--ink-muted)' }}>
                  H={dataset.history_steps} ({dataset.history_steps * activeStepHours}h · {activeVars.length * dataset.history_steps}ch)
                </span>
              </div>
              <div className="tag-wrap">
                {activeVars.map((v) => {
                  const meta = getWeatherVarMeta(v);
                  return (
                    <span
                      key={v}
                      className="domain-chip domain-Spectral"
                      title={`${meta.name} (${meta.unit})`}
                    >
                      {v}
                    </span>
                  );
                })}
                {activeVars.length === 0 && (
                  <span style={{ fontSize: 10, color: 'var(--ink-muted)' }}>未選択</span>
                )}
              </div>
            </div>
            <button type="button" className="btn btn-sm" style={{ flexShrink: 0 }} onClick={onOpenData} title="Data Studio で変数・特徴量を変更">
              <Database size={11} />
            </button>
          </div>

          <div className="recipe-row">
            <div style={{ minWidth: 0, flex: 1 }}>
              <span className="recipe-label">特徴量 (Static / Forcing)</span>
              <div className="tag-wrap">
                {activeStaticKeys.map((k) => {
                  const meta = STATIC_FEATURE_OPTIONS.find((o) => o.key === k);
                  return (
                    <span key={k} className="domain-chip domain-Grid">{meta?.shortLabel ?? k}</span>
                  );
                })}
                {activeForcingKeys.map((k) => {
                  const meta = FORCING_FEATURE_OPTIONS.find((o) => o.key === k);
                  return (
                    <span key={k} className="domain-chip domain-Tokens">{meta?.shortLabel ?? k}</span>
                  );
                })}
                {activeStaticKeys.length === 0 && activeForcingKeys.length === 0 && (
                  <span style={{ fontSize: 10, color: 'var(--ink-muted)' }}>予報変数のみ（Static/Forcing OFF）</span>
                )}
              </div>
            </div>
          </div>

          {packVarMismatch && selectedPack && (
            <div className="diag-card warn" style={{ padding: '5px 7px' }}>
              <p style={{ fontSize: 10 }}>
                選択パックの変数 ({selectedPack.variables.join(', ')}) と Data Studio 設定 ({dataset.variables.join(', ')}) が異なります。学習時はパックの変数に自動一致されます。
              </p>
            </div>
          )}
        </div>

        <div>
          <h2 className="section-title" style={{ marginBottom: 8 }}>学習設定 &amp; データパック</h2>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
            <div className="field">
              <label className="field-label">使用データセット</label>
              <select
                id="train-pack-select"
                className="select mono"
                value={activePackId ?? '__sim__'}
                onChange={(e) => onSelectPack(e.target.value === '__sim__' ? null : e.target.value)}
              >
                {realPacks.map((p) => {
                  const packRes = getResolutionSpec(p.resolution_key);
                  return (
                    <option key={p.pack_id} value={p.pack_id}>
                      [{packRes.shortLabel}] {p.pack_id}
                    </option>
                  );
                })}
                <option value="__sim__">[デモ] シミュレーションのみ</option>
              </select>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1.35fr 1fr', gap: 6 }}>
              <div className="field">
                <label className="field-label" htmlFor="run-name-input">実験名（任意）</label>
                <input
                  id="run-name-input"
                  type="text"
                  className="input"
                  style={{ fontSize: 11 }}
                  placeholder={`空欄時: ${ir.name}`}
                  value={trainCfg.run_name ?? ''}
                  onChange={(e) => setTrainCfg({ ...trainCfg, run_name: e.target.value })}
                />
              </div>
              <div className="field">
                <label className="field-label" htmlFor="run-folder-input">フォルダ（任意）</label>
                <input
                  id="run-folder-input"
                  type="text"
                  className="input"
                  style={{ fontSize: 11 }}
                  placeholder="例: Z500比較"
                  value={trainCfg.folder ?? ''}
                  onChange={(e) => setTrainCfg({ ...trainCfg, folder: e.target.value })}
                />
              </div>
            </div>

            <div className="field">
              <label className="field-label" htmlFor="run-note-input">実験メモ（任意）</label>
              <input
                id="run-note-input"
                type="text"
                className="input"
                style={{ fontSize: 11 }}
                placeholder="例: orog抜き + Huber(δ=0.75) テスト"
                value={trainCfg.run_note ?? ''}
                onChange={(e) => setTrainCfg({ ...trainCfg, run_note: e.target.value })}
              />
            </div>

            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, padding: '4px 8px', background: canRealTrain ? 'var(--green-soft)' : 'var(--bg-subtle)', border: `1px solid ${canRealTrain ? '#b5dfca' : 'var(--border)'}`, borderRadius: 5, fontSize: 10.5 }}>
              <span style={{ fontWeight: 600, color: canRealTrain ? 'var(--green)' : 'var(--ink-secondary)' }}>
                {canRealTrain ? `学習実行可能 (${health.device ?? 'cpu'})` : 'デモ・シミュレーションモード'}
              </span>
              <HelpTip title={canRealTrain ? '学習モード' : 'シミュレーションモード'} align="right">
                {canRealTrain
                  ? `Model Editor の DAG を動的コンパイルし、${health.device ?? 'cpu'} 上でデータパック (${activeRes.shortLabel}) を学習して Verification へ自動保存します。`
                  : 'Tab 1 (Data Studio) でデータパックを取得すると、学習および Verification パネルが使えます。'}
              </HelpTip>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
              <div className="field">
                <label className="field-label" htmlFor="epochs-input">
                  {trainCfg.rollout_curriculum ? (
                    <TermTip
                      title="合計エポック数（Rollout ステージ合計）"
                      tip="Rollout カリキュラムが ON のときは、下の各ステージのエポック数を合計した値が自動で入ります。変更したい場合は各ステージの ep 数を編集するか、Rollout カリキュラムを OFF にしてください。"
                    >
                      合計エポック数 (Rollout合計)
                    </TermTip>
                  ) : (
                    'エポック数'
                  )}
                </label>
                <input
                  id="epochs-input"
                  type="number"
                  className="input mono"
                  min={1}
                  max={200}
                  disabled={trainCfg.rollout_curriculum}
                  title={trainCfg.rollout_curriculum ? '下の Rollout カリキュラムの各ステージのエポック合計で決まります' : undefined}
                  value={trainCfg.epochs}
                  onChange={(e) => setTrainCfg({ ...trainCfg, epochs: Math.max(1, Math.min(200, Number(e.target.value) || 1)) })}
                />
              </div>
              <div className="field">
                <label className="field-label">Device</label>
                <select
                  className="select mono"
                  value={trainCfg.device}
                  onChange={(e) => setTrainCfg({ ...trainCfg, device: e.target.value as TrainConfig['device'] })}
                >
                  <option value="auto">
                    auto ({health.gpu_name ? `cuda: ${health.gpu_name}` : health.device ?? 'cpu'})
                  </option>
                  <option value="cuda">cuda</option>
                  <option value="mps">mps</option>
                  <option value="cpu">cpu</option>
                </select>
              </div>
            </div>

            <LossDesigner
              value={activeLossCfg}
              variables={selectedPack?.variables ?? dataset.variables}
              resolution={activeRes.key}
              presets={lossPresets}
              health={health}
              onChange={(nextLoss) =>
                setTrainCfg({
                  ...trainCfg,
                  loss_type: nextLoss.mode === 'custom' ? 'custom' : 'composite',
                  loss_config: nextLoss,
                })
              }
              onSaveLoss={onSaveLoss}
              onDeleteLoss={onDeleteLoss}
            />

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
              <div className="field">
                <label className="field-label">
                  <TermTip
                    title="Batch Size"
                    tip="1 回の勾配更新でまとめて処理するサンプル数。GPU なら 64〜128 が高速です。240×121 の多ステップ Rollout 時は VRAM 保護のため自動で上限調整されます。"
                  >
                    Batch{health.device === 'cuda' ? ' (GPU推奨: 64〜128)' : ''}
                  </TermTip>
                </label>
                <select
                  className="select mono"
                  value={trainCfg.batch_size}
                  onChange={(e) => setTrainCfg({ ...trainCfg, batch_size: Number(e.target.value) })}
                >
                  <option value={8}>8</option>
                  <option value={16}>16</option>
                  <option value={32}>32</option>
                  <option value={64}>64</option>
                  <option value={128}>128</option>
                  <option value={256}>256</option>
                </select>
              </div>
              <div className="field">
                <label className="field-label" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 4 }} htmlFor="train-lr-input">
                  <TermTip
                    title="学習率 (Learning Rate)"
                    tip="基準となる初期学習率です。0.0002 や 2e-4 のように直接入力でき、右のプルダウンから定番値も選べます。既定では Cosine Decay で減衰します（詳細は下の「学習の詳細設定」から変更可）。"
                  >
                    LR
                  </TermTip>
                  <span className="mono" style={{ fontSize: 9.5, fontWeight: 500, color: 'var(--ink-muted)' }}>
                    {shortScheduleBadge(trainCfg)}
                  </span>
                </label>
                <div style={{ display: 'flex', gap: 4, alignItems: 'stretch' }}>
                  <input
                    id="train-lr-input"
                    type="text"
                    className="input mono"
                    style={{ flex: 1, minWidth: 0 }}
                    placeholder="例: 2e-4"
                    disabled={isRunning}
                    value={lrDraft ?? formatLRCompact(trainCfg.learning_rate)}
                    onFocus={() => setLrDraft(formatLRCompact(trainCfg.learning_rate))}
                    onChange={(e) => {
                      const raw = e.target.value;
                      setLrDraft(raw);
                      const parsed = Number(raw);
                      if (raw.trim() !== '' && Number.isFinite(parsed) && parsed > 0) {
                        const clamped = Math.max(1e-7, Math.min(1.0, parsed));
                        setTrainCfg({ ...trainCfg, learning_rate: clamped });
                      }
                    }}
                    onBlur={() => {
                      const draft = lrDraft ?? '';
                      const parsed = Number(draft);
                      if (draft.trim() !== '' && Number.isFinite(parsed) && parsed > 0) {
                        const clamped = Math.max(1e-7, Math.min(1.0, parsed));
                        if (Math.abs(clamped - trainCfg.learning_rate) > 1e-12) {
                          setTrainCfg({ ...trainCfg, learning_rate: clamped });
                        }
                      }
                      setLrDraft(null);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.currentTarget.blur();
                      }
                    }}
                  />
                  <select
                    id="train-lr-preset-select"
                    className="select mono"
                    aria-label="学習率プリセット"
                    title="よく使う学習率から選択"
                    disabled={isRunning}
                    value=""
                    style={{ width: 26, flexShrink: 0, padding: '0 2px', textAlign: 'center' }}
                    onChange={(e) => {
                      const parsed = Number(e.target.value);
                      if (Number.isFinite(parsed) && parsed > 0) {
                        setLrDraft(null);
                        setTrainCfg({ ...trainCfg, learning_rate: parsed });
                      }
                    }}
                  >
                    <option value="" disabled>
                      ▾
                    </option>
                    <option value="0.003">3e-3</option>
                    <option value="0.001">1e-3</option>
                    <option value="0.0005">5e-4</option>
                    <option value="0.0003">3e-4</option>
                    <option value="0.0001">1e-4</option>
                    <option value="0.00005">5e-5</option>
                  </select>
                </div>
              </div>
            </div>

            {canRealTrain && (
              <div className="field">
                <label className="field-label">
                  <TermTip
                    title="最大バッチ数 / epoch"
                    tip="1 エポックで処理するバッチ数の上限。0 を指定すると学習データ全件を使います。CPU 環境で素早く動作確認したいときは 16〜32 に設定すると数秒/epoch で回せます。"
                  >
                    最大バッチ数/epoch（0=全件 / CPU高速確認用）
                  </TermTip>
                </label>
                <input
                  type="number"
                  className="input mono"
                  min={0}
                  max={500}
                  step={8}
                  value={trainCfg.max_batches_per_epoch}
                  onChange={(e) => setTrainCfg({ ...trainCfg, max_batches_per_epoch: Number(e.target.value) })}
                />
              </div>
            )}

            {(() => {
              const curStages: RolloutStage[] =
                trainCfg.rollout_schedule && trainCfg.rollout_schedule.length > 0
                  ? trainCfg.rollout_schedule
                  : defaultRolloutSchedule(trainCfg.epochs);
              const applyStages = (nextStages: RolloutStage[]) => {
                const cleaned = nextStages.map((s) => ({
                  steps: Math.max(1, Math.min(12, Math.round(s.steps || 1))),
                  epochs: Math.max(1, Math.min(100, Math.round(s.epochs || 1))),
                  ...(s.lr_scale !== undefined ? { lr_scale: s.lr_scale } : {}),
                }));
                const sumEp = cleaned.reduce((acc, s) => acc + s.epochs, 0);
                setTrainCfg({
                  ...trainCfg,
                  rollout_curriculum: true,
                  rollout_schedule: cleaned,
                  epochs: Math.min(200, sumEp),
                });
              };
              const stepH = selectedPack?.config?.step_hours ?? dataset.step_hours ?? 6;
              const maxK = Math.max(2, Math.min(12, ...curStages.map((s) => s.steps)));
              const patchLossRollout = (partial: Partial<LossConfig>) =>
                setTrainCfg({
                  ...trainCfg,
                  loss_type: activeLossCfg.mode === 'custom' ? 'custom' : 'composite',
                  loss_config: { ...activeLossCfg, ...partial },
                });
              const curWeights =
                activeLossCfg.rollout_step_weights && activeLossCfg.rollout_step_weights.length > 0
                  ? activeLossCfg.rollout_step_weights
                  : Array.from({ length: maxK }, () => 1.0);
              const sumW = curWeights.reduce((acc, v) => acc + Math.max(0, v), 0);
              const normW =
                sumW > 1e-8
                  ? curWeights.map((v) => (Math.max(0, v) / (sumW / curWeights.length)).toFixed(2))
                  : curWeights.map(() => '1.00');
              const setCustomWeights = (next: number[]) =>
                patchLossRollout({
                  rollout_weight_mode: 'custom',
                  rollout_step_weights: next.map((v) => Math.max(0, Number(v.toFixed(3)))),
                });
              const weightBadge =
                activeLossCfg.rollout_weight_mode === 'decay'
                  ? ' · 重み: 前半重視'
                  : activeLossCfg.rollout_weight_mode === 'final_focus'
                    ? ' · 重み: 後半重視'
                    : activeLossCfg.rollout_weight_mode === 'custom'
                      ? ' · 重み: 任意'
                      : '';
              return (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  <label className={`checkbox-row ${trainCfg.rollout_curriculum ? 'checked' : ''}`}>
                    <span>
                      <strong style={{ fontSize: 11.5 }}>
                        <TermTip
                          title="Rollout カリキュラム"
                          tip="モデルの予測出力を次ステップの入力へ戻す自己回帰ロールアウトを K ステップ分つなげて誤差逆伝播する学習手法です。1→2→4 step と段階的に伸ばすことで、長期予報での誤差蓄積や発散を大幅に抑えます。"
                        >
                          Rollout カリキュラム
                        </TermTip>
                      </strong>
                      <span style={{ display: 'block', fontSize: 10, color: 'var(--ink-muted)' }}>
                        {trainCfg.rollout_curriculum
                          ? `${curStages.map((s) => `${s.steps}st×${s.epochs}ep`).join(' → ')}${weightBadge}`
                          : 'OFF（1-step のみで学習）'}
                      </span>
                    </span>
                    <input
                      type="checkbox"
                      checked={trainCfg.rollout_curriculum}
                      onChange={(e) => {
                        const on = e.target.checked;
                        if (on) {
                          const seeded =
                            trainCfg.rollout_schedule && trainCfg.rollout_schedule.length > 0
                              ? trainCfg.rollout_schedule
                              : defaultRolloutSchedule(trainCfg.epochs);
                          applyStages(seeded);
                        } else {
                          setTrainCfg({ ...trainCfg, rollout_curriculum: false });
                        }
                      }}
                    />
                  </label>

                  {trainCfg.rollout_curriculum && (
                    <div
                      style={{
                        padding: '7px 8px',
                        borderRadius: 6,
                        border: '1px solid var(--border)',
                        background: 'var(--bg-subtle)',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 6,
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 4, flexWrap: 'wrap' }}>
                        <span style={{ fontSize: 10, fontWeight: 700, color: 'var(--ink-secondary)' }}>
                          ステージ設定（計 {curStages.reduce((a, s) => a + s.epochs, 0)} ep）
                        </span>
                        <div style={{ display: 'flex', gap: 3 }}>
                          <button
                            type="button"
                            className="btn btn-sm btn-ghost"
                            style={{ padding: '1px 5px', fontSize: 9.5 }}
                            onClick={() => applyStages([{ steps: 1, epochs: 6 }, { steps: 2, epochs: 4 }, { steps: 4, epochs: 2 }])}
                          >
                            1→2→4
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm btn-ghost"
                            style={{ padding: '1px 5px', fontSize: 9.5 }}
                            onClick={() => applyStages([{ steps: 1, epochs: 8 }, { steps: 4, epochs: 4 }])}
                          >
                            1→4
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm btn-ghost"
                            style={{ padding: '1px 5px', fontSize: 9.5 }}
                            onClick={() => applyStages([{ steps: 1, epochs: 8 }, { steps: 2, epochs: 4 }, { steps: 4, epochs: 4 }, { steps: 8, epochs: 2 }])}
                          >
                            1→2→4→8
                          </button>
                        </div>
                      </div>

                      <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                        {curStages.map((st, idx) => (
                          <div
                            key={idx}
                            style={{
                              display: 'grid',
                              gridTemplateColumns: '18px 1fr 1fr auto',
                              gap: 4,
                              alignItems: 'center',
                            }}
                          >
                            <span className="mono" style={{ fontSize: 10, color: 'var(--ink-muted)' }}>
                              #{idx + 1}
                            </span>
                            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 3, fontSize: 10 }}>
                              <input
                                type="number"
                                className="input mono"
                                style={{ width: 46, padding: '2px 5px', fontSize: 11 }}
                                min={1}
                                max={12}
                                value={st.steps}
                                onChange={(e) => {
                                  const next = [...curStages];
                                  next[idx] = { ...st, steps: Number(e.target.value) || 1 };
                                  applyStages(next);
                                }}
                              />
                              <span style={{ color: 'var(--ink-secondary)', whiteSpace: 'nowrap' }}>
                                st ({st.steps * stepH}h)
                              </span>
                            </label>
                            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 3, fontSize: 10 }}>
                              <input
                                type="number"
                                className="input mono"
                                style={{ width: 46, padding: '2px 5px', fontSize: 11 }}
                                min={1}
                                max={100}
                                value={st.epochs}
                                onChange={(e) => {
                                  const next = [...curStages];
                                  next[idx] = { ...st, epochs: Number(e.target.value) || 1 };
                                  applyStages(next);
                                }}
                              />
                              <span style={{ color: 'var(--ink-secondary)' }}>ep</span>
                            </label>
                            <button
                              type="button"
                              className="btn-icon-del"
                              title="ステージを削除"
                              disabled={curStages.length <= 1}
                              onClick={() => applyStages(curStages.filter((_, i) => i !== idx))}
                            >
                              <Trash2 size={11} />
                            </button>
                          </div>
                        ))}
                      </div>

                      <button
                        type="button"
                        className="btn btn-sm"
                        style={{ padding: '2px 6px', fontSize: 10.5 }}
                        onClick={() => {
                          const lastK = curStages[curStages.length - 1]?.steps ?? 1;
                          const nextK = Math.min(12, lastK * 2);
                          applyStages([...curStages, { steps: nextK, epochs: 2 }]);
                        }}
                      >
                        <Plus size={11} />
                        ステージ追加
                      </button>

                      {/* Rollout Step Weights inside Rollout Curriculum */}
                      <div style={{ marginTop: 2, paddingTop: 6, borderTop: '1px dashed var(--border)', display: 'flex', flexDirection: 'column', gap: 5 }}>
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                          <span style={{ fontSize: 10.5, fontWeight: 600, color: 'var(--ink-secondary)' }}>
                            <TermTip
                              title="Rollout ステップ重み"
                              tip="多ステップ（K≥2）をまとめて学習するとき、1 step 先〜K step 先の各ステップの誤差に掛ける重み配分です（平均 1 に自動正規化）。均等＝全ステップ等価、前半重視＝安定優先、後半重視＝長期精度重視、任意指定＝ステップごとに自由設定。"
                            >
                              ステップ重み
                            </TermTip>
                          </span>
                          <select
                            id="loss-rollout-weight-mode"
                            className="select"
                            style={{ fontSize: 10.5, padding: '2px 5px', maxWidth: 138 }}
                            value={activeLossCfg.rollout_weight_mode}
                            onChange={(e) => {
                              const nextMode = e.target.value as LossConfig['rollout_weight_mode'];
                              if (nextMode === 'custom') {
                                const seed =
                                  activeLossCfg.rollout_step_weights && activeLossCfg.rollout_step_weights.length >= 2
                                    ? activeLossCfg.rollout_step_weights
                                    : Array.from({ length: maxK }, () => 1.0);
                                patchLossRollout({ rollout_weight_mode: 'custom', rollout_step_weights: seed });
                              } else {
                                patchLossRollout({ rollout_weight_mode: nextMode });
                              }
                            }}
                          >
                            <option value="uniform">均等 (1, 1, ...)</option>
                            <option value="decay">前半重視 (0.75^k)</option>
                            <option value="final_focus">後半重視 (0.6→1.4)</option>
                            <option value="custom">任意指定 (カスタム)</option>
                          </select>
                        </div>

                        {activeLossCfg.rollout_weight_mode === 'custom' && (
                          <div className="rollout-weights-box" style={{ background: 'var(--bg-surface)' }}>
                            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 4, flexWrap: 'wrap' }}>
                              <span style={{ fontSize: 10, fontWeight: 600, color: 'var(--ink-secondary)' }}>
                                各ステップ重み（{curWeights.length} step）
                              </span>
                              <div style={{ display: 'inline-flex', alignItems: 'center', gap: 3 }}>
                                <button
                                  type="button"
                                  className="btn-link"
                                  style={{ fontSize: 9.5 }}
                                  onClick={() => setCustomWeights(Array.from({ length: curWeights.length }, () => 1.0))}
                                >
                                  均等
                                </button>
                                <button
                                  type="button"
                                  className="btn-link"
                                  style={{ fontSize: 9.5 }}
                                  onClick={() =>
                                    setCustomWeights(
                                      Array.from({ length: curWeights.length }, (_, i) => Number((0.75 ** i).toFixed(2)))
                                    )
                                  }
                                >
                                  減衰
                                </button>
                                <button
                                  type="button"
                                  className="btn-link"
                                  style={{ fontSize: 9.5 }}
                                  onClick={() =>
                                    setCustomWeights(
                                      Array.from({ length: curWeights.length }, (_, i) =>
                                        Number((0.6 + (0.8 * i) / Math.max(1, curWeights.length - 1)).toFixed(2))
                                      )
                                    )
                                  }
                                >
                                  増加
                                </button>
                                <button
                                  type="button"
                                  className="btn btn-sm"
                                  style={{ padding: '1px 4px' }}
                                  title="ステップ数を減らす"
                                  disabled={curWeights.length <= 2}
                                  onClick={() => setCustomWeights(curWeights.slice(0, -1))}
                                >
                                  <Minus size={10} />
                                </button>
                                <button
                                  type="button"
                                  className="btn btn-sm"
                                  style={{ padding: '1px 4px' }}
                                  title="ステップ数を増やす"
                                  disabled={curWeights.length >= 12}
                                  onClick={() => setCustomWeights([...curWeights, curWeights[curWeights.length - 1] ?? 1.0])}
                                >
                                  <Plus size={10} />
                                </button>
                              </div>
                            </div>
                            <div className="rollout-weights-grid">
                              {curWeights.map((wVal, idx) => (
                                <div key={idx} className="rollout-weight-cell">
                                  <span className="mono">S{idx + 1}</span>
                                  <input
                                    type="number"
                                    className="input mono"
                                    min={0}
                                    max={10}
                                    step={0.1}
                                    value={wVal}
                                    onChange={(e) => {
                                      const next = [...curWeights];
                                      next[idx] = Math.max(0, Number(e.target.value) || 0);
                                      setCustomWeights(next);
                                    }}
                                  />
                                </div>
                              ))}
                            </div>
                            <div className="mono" style={{ fontSize: 9.5, color: 'var(--ink-muted)' }}>
                              正規化後 (平均=1): [{normW.join(', ')}]
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              );
            })()}

            <TrainAdvancedSettings
              trainCfg={trainCfg}
              stepHours={selectedPack?.config?.step_hours ?? dataset.step_hours ?? 6}
              disabled={isRunning}
              onChange={setTrainCfg}
            />

            {vitPatchDiag && (
              <div className="diag-card warn" style={{ padding: '7px 9px', gap: 6 }}>
                <strong style={{ fontSize: 11 }}>
                  {vitPatchDiag.code === 'VIT_TOKEN_EXPLOSION'
                    ? `⚠️ トークン過多 (${activeRes.shortLabel})`
                    : `💡 ViT パッチサイズ推奨 (${activeRes.shortLabel})`}
                </strong>
                <p style={{ fontSize: 10.5, margin: 0 }}>{vitPatchDiag.message}</p>
                {onChangeIR &&
                  (ir.macro_graph.nodes.some((n) => n.op === 'PatchEmbed') ||
                    Object.values(ir.subgraphs).some((sg) => sg.nodes.some((n) => n.op === 'PatchEmbed'))) && (
                    <button
                      id="btn-train-apply-rec-patch"
                      type="button"
                      className="btn btn-sm btn-primary"
                      style={{ alignSelf: 'flex-start', marginTop: 2 }}
                      onClick={() => onChangeIR(applyRecommendedPatchSize(ir, activeRes.recommendedPatchSize))}
                    >
                      推奨 patch_size ({activeRes.recommendedPatchSize}×{activeRes.recommendedPatchSize}) を適用
                    </button>
                  )}
              </div>
            )}

            {(() => {
              const bs = validation.estimated_vram_batch_size ?? trainCfg.batch_size;
              const budget = validation.vram_budget_gb ?? 15.0;
              const detected = Boolean(validation.vram_budget_detected);
              const kMax = validation.estimated_max_rollout_steps ?? 1;
              const rollVram = validation.estimated_rollout_vram_gb ?? validation.estimated_vram_gb;
              const rollMinVram = validation.estimated_rollout_min_vram_gb ?? validation.estimated_vram_gb;
              const isImpossible = vramDiag?.code === 'VRAM_ROLLOUT_IMPOSSIBLE';
              const valColor = isImpossible || vramDiag?.code === 'HIGH_VRAM_RISK'
                ? 'var(--crimson)'
                : vramDiag?.code === 'ROLLOUT_VRAM_CAUTION'
                  ? 'var(--amber)'
                  : 'var(--ink-primary)';
              return (
                <div
                  className="mono"
                  style={{
                    fontSize: 10,
                    color: 'var(--ink-secondary)',
                    background: 'var(--bg-subtle)',
                    border: '1px solid var(--border)',
                    borderRadius: 'var(--radius-sm)',
                    padding: '5px 8px',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 2,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6 }}>
                    <span>推定 VRAM (B={bs})</span>
                    <strong style={{ color: valColor }}>
                      {validation.estimated_vram_gb.toFixed(2)} / {budget.toFixed(1)} GB
                      {detected ? '' : ' (目安)'}
                    </strong>
                  </div>
                  {kMax > 1 && (
                    <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6, color: 'var(--ink-muted)' }}>
                      <span>最大 {kMax}-step Rollout</span>
                      <span>
                        約 {rollVram.toFixed(1)} GB (B=1: {rollMinVram.toFixed(1)} GB)
                      </span>
                    </div>
                  )}
                </div>
              );
            })()}

            {vramDiag && (
              <div
                className={`diag-card ${vramDiag.severity === 'error' ? 'error' : 'warn'}`}
                role={vramDiag.severity === 'error' ? 'alert' : undefined}
                style={{ padding: '7px 9px', gap: 4 }}
              >
                <strong style={{ fontSize: 11 }}>
                  {vramDiag.severity === 'error' ? '🛑 ' : '⚠️ '}
                  {vramDiag.title}
                </strong>
                <p style={{ fontSize: 10.5, margin: 0 }}>{vramDiag.message}</p>
              </div>
            )}

            <div style={{ display: 'flex', gap: 6, marginTop: 2 }}>
              {!isRunning ? (
                <button
                  id="btn-start-train"
                  type="button"
                  className="btn btn-primary"
                  style={{ flex: 1 }}
                  disabled={!validation.valid}
                  onClick={handleStartTrain}
                >
                  <Zap size={13} />
                  {canRealTrain ? '学習を開始' : 'デモ学習を実行'}
                </button>
              ) : (
                <button id="btn-stop-train" type="button" className="btn btn-danger" style={{ flex: 1 }} onClick={handleStop}>
                  <Square size={12} />
                  停止
                </button>
              )}
            </div>

            {lastCompletedRealRunId && (
              <button
                id="btn-jump-verify"
                type="button"
                className="btn btn-teal"
                onClick={() => onOpenVerification(lastCompletedRealRunId)}
              >
                Verification パネルで詳しく検証
                <ArrowRight size={13} />
              </button>
            )}

            {!validation.valid && (
              <div className="diag-card error">
                <p>Model Editor に形状エラーがあるため学習を開始できません。</p>
              </div>
            )}
          </div>
        </div>

        <hr style={{ border: 'none', borderTop: '1px solid var(--border)', margin: 0 }} />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <h2 className="section-title">クイック A/B 比較</h2>
          <button id="btn-pin-run-a" type="button" className="btn btn-sm" onClick={handlePinRunA}>
            <Bookmark size={12} />
            現在の結果を Run A として固定
          </button>
          {runA && (
            <div className="diag-card ok">
              <strong>{runA.label}</strong>
              <p className="mono">
                72h RMSE: {runA.metrics.model_rmse[11]} · ACC: {runA.metrics.model_acc[11].toFixed(3)}
              </p>
              <button
                type="button"
                className="btn btn-sm btn-ghost"
                style={{ alignSelf: 'flex-start', padding: '2px 4px', marginTop: 2 }}
                onClick={() => setRunA(null)}
              >
                比較解除
              </button>
            </div>
          )}
        </div>
      </aside>

      <main className="train-main">
        {/* Top strip: KPIs + Loss chart */}
        <div className="train-top-strip">
          <div className="surface-panel">
            <div className="panel-header">
              <h2>
                学習状況 &amp; 72時間先スコア{' '}
                {runModeLabel === 'sim' && (
                  <span className="sev-badge sev-info" style={{ marginLeft: 6 }}>DEMO</span>
                )}
              </h2>
              {(() => {
                const badgeCls = errorMessage
                  ? 'sev-error'
                  : isRunning
                    ? statusLevel === 'warn'
                      ? 'sev-warn'
                      : 'sev-info'
                    : statusLevel === 'warn'
                      ? 'sev-warn'
                      : 'sev-ok';
                let badgeText = stage;
                if (errorMessage) {
                  badgeText = 'エラー停止';
                } else if (isRunning) {
                  if (liveProgress && liveProgress.phase === 'train' && liveProgress.totalBatches > 0) {
                    badgeText = `Epoch ${liveProgress.epoch}/${displayTotalEpochs} · Batch ${liveProgress.batch}/${liveProgress.totalBatches}`;
                  } else if (liveProgress && liveProgress.phase === 'val') {
                    badgeText = `Epoch ${liveProgress.epoch}/${displayTotalEpochs} · 検証評価中`;
                  } else if (liveProgress && liveProgress.phase === 'quick_eval') {
                    badgeText = `Epoch ${liveProgress.epoch}/${displayTotalEpochs} · 120h検証中`;
                  } else if (liveProgress && liveProgress.phase === 'full_eval') {
                    badgeText = 'フル検証実行中';
                  } else {
                    badgeText = `Epoch ${epoch}/${displayTotalEpochs} · ${stage}`;
                  }
                }
                return <span className={`sev-badge ${badgeCls}`}>{badgeText}</span>;
              })()}
            </div>
            <div className="surface-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div className="kpi-row" style={{ gridTemplateColumns: 'repeat(3, minmax(0, 1fr))' }}>
                <div className="kpi-item">
                  <div className="kpi-label">72h RMSE ({varMeta.unit})</div>
                  <div className="kpi-val">{rmse72.toFixed(1)}</div>
                  <div className="kpi-sub">
                    {marginPct >= 0 ? `持続予報より ${marginPct}% 改善` : `持続予報比 ${marginPct}%`}
                  </div>
                </div>
                <div className="kpi-item">
                  <div className="kpi-label">72h ACC</div>
                  <div className="kpi-val">{acc72.toFixed(3)}</div>
                  <div className="kpi-sub">実用目安: 0.600 以上</div>
                </div>
                <div className="kpi-item">
                  <div className="kpi-label">モデル規模</div>
                  <div className="kpi-val">{(validation.total_params / 1e3).toFixed(0)}K</div>
                  <div className="kpi-sub">LN: {validation.ln_style.toUpperCase()}</div>
                </div>
              </div>
              {(() => {
                const progressPct = liveProgress
                  ? Math.min(100, Math.max(0, liveProgress.progressFrac * 100))
                  : Math.min(100, (epoch / Math.max(1, displayTotalEpochs)) * 100);
                return (
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${progressPct.toFixed(1)}%`,
                        ...(errorMessage ? { background: 'var(--crimson)' } : {}),
                      }}
                    />
                  </div>
                );
              })()}
              {isRunning && liveProgress && (
                <div
                  className="mono"
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 8,
                    fontSize: 10.5,
                    color: 'var(--cobalt)',
                    fontWeight: 600,
                  }}
                >
                  <span>
                    {liveProgress.phase === 'train' && liveProgress.totalBatches > 0
                      ? `Epoch ${liveProgress.epoch}/${displayTotalEpochs} · Batch ${liveProgress.batch}/${liveProgress.totalBatches} (${Math.round((liveProgress.batch / Math.max(1, liveProgress.totalBatches)) * 100)}%)`
                      : liveProgress.phase === 'val'
                        ? `Epoch ${liveProgress.epoch}/${displayTotalEpochs} · 検証データ評価中...`
                        : liveProgress.phase === 'quick_eval'
                          ? `Epoch ${liveProgress.epoch}/${displayTotalEpochs} · 120h クイック検証中...`
                          : liveProgress.phase === 'full_eval'
                            ? 'テストデータでフル検証中...'
                            : `${stage}`}
                  </span>
                  <span>
                    {liveProgress.batchLoss !== undefined ? `loss=${liveProgress.batchLoss.toFixed(4)}` : ''}
                    {liveProgress.elapsedSec !== undefined
                      ? `${liveProgress.batchLoss !== undefined ? ' · ' : ''}${liveProgress.elapsedSec.toFixed(1)}s`
                      : ''}
                  </span>
                </div>
              )}
              {perfSummary &&
                (perfSummary.data_residency ||
                  perfSummary.amp_mode ||
                  perfSummary.effective_batch_size !== undefined ||
                  perfSummary.epoch_sec !== undefined ||
                  perfSummary.samples_per_sec !== undefined ||
                  perfSummary.current_lr !== undefined) && (() => {
                  const parts: string[] = [];
                  if (perfSummary.data_residency) {
                    parts.push(
                      perfSummary.data_residency === 'gpu-resident'
                        ? 'GPU常駐'
                        : perfSummary.data_residency === 'pinned-host'
                          ? 'Pinned転送'
                          : 'RAM常駐'
                    );
                  }
                  if (perfSummary.amp_mode) parts.push(perfSummary.amp_mode);
                  if (perfSummary.effective_batch_size) parts.push(`B=${perfSummary.effective_batch_size}`);
                  if (perfSummary.current_lr !== undefined) parts.push(`lr=${formatLRCompact(perfSummary.current_lr)}`);
                  if (perfSummary.epoch_sec !== undefined) {
                    const sps = perfSummary.samples_per_sec ? ` (${perfSummary.samples_per_sec} samples/s)` : '';
                    parts.push(`${perfSummary.epoch_sec.toFixed(2)}s/ep${sps}`);
                  } else if (perfSummary.samples_per_sec !== undefined) {
                    parts.push(`${perfSummary.samples_per_sec} samples/s`);
                  }
                  return (
                    <div
                      className="mono"
                      style={{
                        fontSize: 10.5,
                        color: 'var(--ink-secondary)',
                        background: 'var(--bg-subtle)',
                        border: '1px solid var(--border)',
                        borderRadius: 'var(--radius-sm)',
                        padding: '3px 8px',
                      }}
                    >
                      {parts.join(' · ')}
                    </div>
                  );
                })()}
              {errorMessage && (
                <div className="diag-card error" role="alert" style={{ padding: '8px 10px', gap: 4 }}>
                  <strong style={{ fontSize: 11.5 }}>学習がエラーで停止しました</strong>
                  <p style={{ fontSize: 11, margin: 0, wordBreak: 'break-word' }}>{errorMessage}</p>
                </div>
              )}
              {oomNotice && !errorMessage && (
                <div className="diag-card warn" style={{ padding: '7px 10px', gap: 3 }}>
                  <strong style={{ fontSize: 11 }}>⚠️ VRAM 不足によるバッチサイズ自動縮小</strong>
                  <p style={{ fontSize: 10.5, margin: 0 }}>{oomNotice}</p>
                </div>
              )}
              {statusMessage && !errorMessage && (
                statusLevel === 'warn' ? (
                  <div className="diag-card warn" style={{ padding: '6px 9px' }}>
                    <p style={{ fontSize: 11, margin: 0 }}>{statusMessage}</p>
                  </div>
                ) : (
                  <div style={{ fontSize: 11, color: 'var(--cobalt)', fontWeight: 500 }}>{statusMessage}</div>
                )
              )}
            </div>
          </div>

          <div className="surface-panel">
            {(() => {
              const lastPt = lossHistory.length > 0 ? lossHistory[lossHistory.length - 1] : null;
              const stageMarkers = buildLossStageMarkers(lossHistory);
              const hasMultiStep = lossHistory.some(
                (p) => (p.rollout_steps ?? 1) > 1 || (p.stage && !p.stage.startsWith('1-step'))
              );
              const has1Step = lossHistory.some((p) => p.val1Step !== undefined);
              const hasLrData = lossHistory.some((p) => p.lr !== undefined);
              const showLrView = lossChartTab === 'lr' && hasLrData;
              const show1StepToggle = !showLrView && hasMultiStep && has1Step;

              const lrSeriesData = showLrView ? buildLRChartSeriesPoints(lossHistory) : null;

              const seriesList =
                show1StepToggle && lossViewMode === '1step'
                  ? [
                      { name: 'Train (1-step)', color: '#0e7c7b', values: lossHistory.map((p) => p.train1Step ?? p.train) },
                      { name: 'Val (1-step)', color: '#7c3aed', values: lossHistory.map((p) => p.val1Step ?? p.val), dashed: true },
                    ]
                  : show1StepToggle && lossViewMode === 'both'
                  ? [
                      { name: 'Train (k-step)', color: '#1565a8', values: lossHistory.map((p) => p.train) },
                      { name: 'Val (k-step)', color: '#b4690e', values: lossHistory.map((p) => p.val), dashed: true },
                      { name: 'Val (1-step)', color: '#0e7c7b', values: lossHistory.map((p) => p.val1Step ?? p.val), width: 1.6 },
                      { name: 'Train (1-step)', color: '#64a6a5', values: lossHistory.map((p) => p.train1Step ?? p.train), dashed: true, width: 1.3 },
                    ]
                  : [
                      { name: hasMultiStep ? 'Train (k-step)' : 'Train Loss', color: '#1565a8', values: lossHistory.map((p) => p.train) },
                      { name: hasMultiStep ? 'Val (k-step)' : 'Val Loss', color: '#b4690e', values: lossHistory.map((p) => p.val), dashed: true },
                    ];

              return (
                <>
                  <div className="panel-header">
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0, flexWrap: 'wrap' }}>
                      <h2>{showLrView ? '学習率 (LR) 推移' : 'Train / Val Loss 推移'}</h2>
                      {lastPt && !showLrView && (
                        <span className="mono" style={{ fontSize: 10, color: 'var(--cobalt)' }}>
                          T:{lastPt.train.toPrecision(3)} / V:{lastPt.val.toPrecision(3)}
                          {show1StepToggle && lastPt.val1Step !== undefined && (
                            <span style={{ color: 'var(--teal)', marginLeft: 5 }}>
                              (1st V:{lastPt.val1Step.toPrecision(3)})
                            </span>
                          )}
                        </span>
                      )}
                      {lastPt && showLrView && lastPt.lr !== undefined && (
                        <span className="mono" style={{ fontSize: 10, color: 'var(--teal)' }}>
                          LR:{formatLRCompact(lastPt.lr)}
                        </span>
                      )}
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 5, flexWrap: 'wrap' }}>
                      {hasLrData && (
                        <div className="seg-group">
                          <button
                            id="loss-chart-tab-loss"
                            type="button"
                            className={`seg-btn ${!showLrView ? 'active' : ''}`}
                            style={{ padding: '2px 5px', fontSize: 9.5 }}
                            onClick={() => setLossChartTab('loss')}
                          >
                            Loss
                          </button>
                          <button
                            id="loss-chart-tab-lr"
                            type="button"
                            className={`seg-btn ${showLrView ? 'active' : ''}`}
                            style={{ padding: '2px 5px', fontSize: 9.5 }}
                            onClick={() => setLossChartTab('lr')}
                          >
                            LR
                          </button>
                        </div>
                      )}
                      {show1StepToggle && (
                        <div className="seg-group">
                          <button
                            type="button"
                            className={`seg-btn ${lossViewMode === 'both' ? 'active' : ''}`}
                            style={{ padding: '2px 5px', fontSize: 9.5 }}
                            onClick={() => setLossViewMode('both')}
                          >
                            両方
                          </button>
                          <button
                            type="button"
                            className={`seg-btn ${lossViewMode === 'kstep' ? 'active' : ''}`}
                            style={{ padding: '2px 5px', fontSize: 9.5 }}
                            onClick={() => setLossViewMode('kstep')}
                          >
                            k-step
                          </button>
                          <button
                            type="button"
                            className={`seg-btn ${lossViewMode === '1step' ? 'active' : ''}`}
                            style={{ padding: '2px 5px', fontSize: 9.5 }}
                            onClick={() => setLossViewMode('1step')}
                          >
                            1-step
                          </button>
                        </div>
                      )}
                      <div className="seg-group">
                        <button
                          type="button"
                          className={`seg-btn ${!lossLogScale ? 'active' : ''}`}
                          style={{ padding: '2px 5px', fontSize: 9.5 }}
                          onClick={() => setLossLogScale(false)}
                        >
                          Linear
                        </button>
                        <button
                          type="button"
                          className={`seg-btn ${lossLogScale ? 'active' : ''}`}
                          style={{ padding: '2px 5px', fontSize: 9.5 }}
                          onClick={() => setLossLogScale(true)}
                        >
                          Log
                        </button>
                      </div>
                      <HelpTip title={showLrView ? 'LR 推移の見方' : 'Loss 推移の見方'} align="right">
                        {showLrView ? (
                          '各エポックのバッチ単位更新における開始・終了 LR を表示します。紫の縦破線は Rollout ステップ数の切替点です。'
                        ) : (
                          <>
                            <p style={{ margin: '0 0 4px' }}>
                              配合: <code className="mono">{activeLossSummary}</code>
                            </p>
                            Rollout ステップ数が増える境界に紫の縦破線（<code className="mono">→ 2-step</code> 等）を表示します。ステップ数が増えると多ステップ合計誤差になるため <strong>k-step Loss</strong> は段差状に跳ねますが、<strong>1-step Loss</strong> を並行表示することで1ステップ精度の連続的な変化を同時に追えます。
                          </>
                        )}
                      </HelpTip>
                    </div>
                  </div>
                  <div className="surface-body" style={{ padding: '8px 10px 6px' }}>
                    {showLrView && lrSeriesData ? (
                      <LineChart
                        xValues={lrSeriesData.xValues}
                        series={[
                          { name: 'Learning Rate', color: '#0e7c7b', values: lrSeriesData.values, width: 2.1 },
                        ]}
                        xLabel="Epoch"
                        yLabel="LR"
                        yMin={lossLogScale ? undefined : 0}
                        logY={lossLogScale}
                        vMarkers={stageMarkers}
                        height={156}
                      />
                    ) : (
                      <LineChart
                        xValues={lossHistory.length > 0 ? lossHistory.map((p) => p.epoch) : [1, 2]}
                        series={seriesList}
                        xLabel="Epoch"
                        yLabel="Loss"
                        logY={lossLogScale}
                        vMarkers={stageMarkers}
                        height={156}
                      />
                    )}
                  </div>
                </>
              );
            })()}
          </div>
        </div>

        {/* Evaluation Curves (Quick live view during training) */}
        <section className="surface-panel">
          <div className="panel-header">
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              <h2>リアルタイム検証スコア</h2>
              <HelpTip title="学習完了後のフル検証" align="left">
                学習が完了するとチェックポイントとテスト期間の検証レポートが自動保存され、<strong>4. Verification</strong> で空間 RMSE / Bias マップ・領域別比較・初期値摂動ロールアウトを実行できます。
              </HelpTip>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <div className="seg-group">
                <button id="chart-tab-rmse" type="button" className={`seg-btn ${chartTab === 'rmse' ? 'active' : ''}`} onClick={() => setChartTab('rmse')}>RMSE</button>
                <button id="chart-tab-acc" type="button" className={`seg-btn ${chartTab === 'acc' ? 'active' : ''}`} onClick={() => setChartTab('acc')}>ACC</button>
                <button id="chart-tab-spec" type="button" className={`seg-btn ${chartTab === 'spec' ? 'active' : ''}`} onClick={() => setChartTab('spec')}>パワースペクトル</button>
              </div>
              <button type="button" className="btn btn-sm" onClick={() => onOpenVerification(lastCompletedRealRunId ?? undefined)}>
                Verification →
              </button>
            </div>
          </div>
          <div className="surface-body" style={{ padding: '10px 14px' }}>
            {chartTab === 'rmse' && (
              <LineChart
                xValues={metrics.lead_hours}
                series={[
                  { name: `現在モデル (${ir.name})`, color: '#1565a8', values: metrics.model_rmse, width: 2.5 },
                  ...(runA ? [{ name: runA.label, color: '#0e7c7b', values: runA.metrics.model_rmse, width: 2 }] : []),
                  { name: '持続予報 (Persistence)', color: '#b4690e', values: metrics.persistence_rmse, dashed: true },
                  { name: '気候値 (Climatology)', color: '#6b7d8e', values: metrics.climatology_rmse, dashed: true, width: 1.5 },
                ]}
                xLabel="予報リードタイム (hours)"
                yLabel={`RMSE (${varMeta.unit})`}
                yMin={0}
                height={188}
              />
            )}
            {chartTab === 'acc' && (
              <LineChart
                xValues={metrics.lead_hours}
                series={[
                  { name: `現在モデル (${ir.name})`, color: '#1565a8', values: metrics.model_acc, width: 2.5 },
                  ...(runA ? [{ name: runA.label, color: '#0e7c7b', values: runA.metrics.model_acc, width: 2 }] : []),
                  { name: '持続予報 (Persistence)', color: '#b4690e', values: metrics.persistence_acc, dashed: true },
                ]}
                xLabel="予報リードタイム (hours)"
                yLabel="ACC"
                yMin={0}
                yMax={1}
                thresholdY={{ value: 0.6, label: 'ACC = 0.6（実用目安）', color: '#0e7c7b' }}
                height={188}
              />
            )}
            {chartTab === 'spec' && (
              <LineChart
                xValues={metrics.wavenumbers}
                series={[
                  { name: 'ERA5 真値', color: '#0f2233', values: metrics.truth_spectrum, width: 2.2 },
                  { name: '予測場 (+72h)', color: '#1565a8', values: metrics.pred_spectrum, width: 2.2 },
                  ...(runA ? [{ name: runA.label, color: '#0e7c7b', values: runA.metrics.pred_spectrum, dashed: true }] : []),
                ]}
                xLabel="東西波数 k"
                yLabel="Power"
                logX
                logY
                height={188}
              />
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
