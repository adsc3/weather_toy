import { useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, RotateCcw } from 'lucide-react';
import {
  DEFAULT_LR_SCHEDULE_CONFIG,
  type LRScheduleConfig,
  type LRScheduleType,
  type LRStageDecayMode,
  type TrainConfig,
} from '../types/modelIr';
import {
  formatLRCompact,
  isAdvancedTrainModified,
  resolveEffectiveStages,
  resolveLRScheduleConfig,
  sampleLRPreviewCurve,
  summarizeAdvancedTrainDiff,
} from '../engine/lrSchedule';
import { TermTip } from './HelpTip';

interface TrainAdvancedSettingsProps {
  trainCfg: TrainConfig;
  stepHours: number;
  disabled?: boolean;
  onChange: (next: TrainConfig) => void;
}

export function TrainAdvancedSettings({
  trainCfg,
  stepHours,
  disabled = false,
  onChange,
}: TrainAdvancedSettingsProps) {
  const [expanded, setExpanded] = useState(false);

  const lrCfg = resolveLRScheduleConfig(trainCfg.lr_schedule);
  const stages = resolveEffectiveStages(trainCfg);
  const hasMultiStages = trainCfg.rollout_curriculum && stages.length >= 2;
  const modified = isAdvancedTrainModified(trainCfg);
  const summary = summarizeAdvancedTrainDiff(trainCfg);

  const weightDecay = trainCfg.weight_decay ?? 1e-4;
  const gradClip = trainCfg.grad_clip ?? 1.0;
  const seed = trainCfg.seed ?? 42;

  const patchSchedule = (partial: Partial<LRScheduleConfig>) => {
    onChange({
      ...trainCfg,
      lr_schedule: { ...lrCfg, ...partial },
    });
  };

  const setStageScale = (idx: number, rawScale: number) => {
    const safeScale = Number.isFinite(rawScale) ? Math.max(0.001, Math.min(10, rawScale)) : 1;
    const nextStages = stages.map((s, i) => (i === idx ? { ...s, lr_scale: safeScale } : { ...s }));
    onChange({
      ...trainCfg,
      rollout_schedule: nextStages,
    });
  };

  const applyScalePreset = (scales: number[]) => {
    const nextStages = stages.map((s, i) => ({
      ...s,
      lr_scale: scales[Math.min(i, scales.length - 1)] ?? 1,
    }));
    onChange({
      ...trainCfg,
      rollout_schedule: nextStages,
      lr_schedule: { ...lrCfg, use_stage_lr_scales: true },
    });
  };

  const handleResetDefaults = () => {
    const cleanedStages =
      trainCfg.rollout_schedule && trainCfg.rollout_schedule.length > 0
        ? trainCfg.rollout_schedule.map((s) => ({ ...s, lr_scale: 1 }))
        : undefined;
    onChange({
      ...trainCfg,
      lr_schedule: { ...DEFAULT_LR_SCHEDULE_CONFIG },
      weight_decay: 1e-4,
      grad_clip: 1.0,
      seed: 42,
      ...(cleanedStages ? { rollout_schedule: cleanedStages } : {}),
    });
  };

  const preview = useMemo(() => {
    if (!expanded) return null;
    return sampleLRPreviewCurve(trainCfg, 12);
  }, [expanded, trainCfg]);

  const floorLr = Math.max(1e-10, trainCfg.learning_rate * lrCfg.min_lr_ratio);

  return (
    <div className={`train-adv-box ${modified ? 'modified' : ''}`}>
      <button
        id="btn-train-advanced-toggle"
        type="button"
        className="train-adv-toggle"
        onClick={() => setExpanded((e) => !e)}
      >
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 3, flexShrink: 0 }}>
          {expanded ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
          <span>学習の詳細設定</span>
        </span>
        <span className="train-adv-summary mono" title={summary}>
          {summary}
        </span>
      </button>

      {expanded && (
        <div className="train-adv-body">
          {/* LR Schedule Mode */}
          <div className="field">
            <div className="field-row">
              <label className="field-label">
                <TermTip
                  title="LR スケジューラ（バッチ単位更新）"
                  tip="各エポック内の全バッチで連続進捗から学習率を滑らかに更新します。短いエポック数や小数 Warmup でも綺麗に効き、OOM 時のバッチ縮小リトライにも安全です。"
                >
                  LR スケジュール
                </TermTip>
              </label>
              {modified && (
                <button
                  type="button"
                  className="btn-link"
                  style={{ fontSize: 10 }}
                  disabled={disabled}
                  onClick={handleResetDefaults}
                >
                  <RotateCcw size={10} />
                  既定値に戻す
                </button>
              )}
            </div>
            <div className="seg-group" style={{ width: '100%' }}>
              {(
                [
                  { id: 'cosine', label: 'Cosine' },
                  { id: 'constant', label: '固定' },
                  { id: 'plateau', label: 'Plateau' },
                ] as Array<{ id: LRScheduleType; label: string }>
              ).map((opt) => (
                <button
                  key={opt.id}
                  id={`lr-sched-${opt.id}`}
                  type="button"
                  className={`seg-btn ${lrCfg.type === opt.id ? 'active' : ''}`}
                  style={{ fontSize: 10.5, padding: '3px 6px' }}
                  disabled={disabled}
                  onClick={() => patchSchedule({ type: opt.id })}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* Schedule Parameters */}
          <div className="train-adv-grid-2">
            <div className="field">
              <label className="field-label" htmlFor="lr-warmup-input">
                <TermTip
                  title="Linear Warmup (epoch)"
                  tip="学習開始直後に基準学習率まで線形に立ち上げる期間。バッチ単位更新のため 0.5 ep のような小数も指定できます。"
                >
                  Warmup (ep)
                </TermTip>
              </label>
              <input
                id="lr-warmup-input"
                type="number"
                className="input mono"
                style={{ fontSize: 11, padding: '3px 6px' }}
                min={0}
                max={50}
                step={0.5}
                disabled={disabled}
                value={lrCfg.warmup_epochs}
                onChange={(e) => {
                  const v = Math.max(0, Math.min(50, Number(e.target.value) || 0));
                  patchSchedule({ warmup_epochs: v });
                }}
              />
            </div>

            {lrCfg.type !== 'constant' ? (
              <div className="field">
                <label className="field-label" htmlFor="lr-min-ratio-input">
                  <TermTip
                    title="最小 LR 比 (min_lr_ratio)"
                    tip="減衰時の下限となる、基準学習率に対する倍率です。例えば 0.05 なら初期 LR の 5% が下限になります。"
                  >
                    最小 LR 比
                  </TermTip>
                  <span className="mono" style={{ fontWeight: 400, fontSize: 9.5, color: 'var(--ink-muted)', marginLeft: 4 }}>
                    → {formatLRCompact(floorLr)}
                  </span>
                </label>
                <input
                  id="lr-min-ratio-input"
                  type="number"
                  className="input mono"
                  style={{ fontSize: 11, padding: '3px 6px' }}
                  min={0}
                  max={1}
                  step={0.01}
                  disabled={disabled}
                  value={lrCfg.min_lr_ratio}
                  onChange={(e) => {
                    const v = Math.max(0, Math.min(1, Number(e.target.value)));
                    patchSchedule({ min_lr_ratio: Number.isFinite(v) ? v : 0.05 });
                  }}
                />
              </div>
            ) : (
              <div className="field" style={{ justifyContent: 'flex-end' }}>
                <span style={{ fontSize: 10, color: 'var(--ink-muted)', paddingBottom: 5 }}>
                  Warmup 後は一定 LR を維持
                </span>
              </div>
            )}
          </div>

          {lrCfg.type === 'plateau' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              <div className="train-adv-grid-2">
                <div className="field">
                  <label className="field-label" htmlFor="lr-plateau-factor">
                    減衰倍率 (factor)
                  </label>
                  <input
                    id="lr-plateau-factor"
                    type="number"
                    className="input mono"
                    style={{ fontSize: 11, padding: '3px 6px' }}
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    disabled={disabled}
                    value={lrCfg.plateau_factor}
                    onChange={(e) => {
                      const v = Math.max(0.05, Math.min(0.95, Number(e.target.value) || 0.5));
                      patchSchedule({ plateau_factor: v });
                    }}
                  />
                </div>
                <div className="field">
                  <label className="field-label" htmlFor="lr-plateau-patience">
                    猶予 (patience ep)
                  </label>
                  <input
                    id="lr-plateau-patience"
                    type="number"
                    className="input mono"
                    style={{ fontSize: 11, padding: '3px 6px' }}
                    min={1}
                    max={20}
                    step={1}
                    disabled={disabled}
                    value={lrCfg.plateau_patience}
                    onChange={(e) => {
                      const v = Math.max(1, Math.min(20, Math.round(Number(e.target.value) || 2)));
                      patchSchedule({ plateau_patience: v });
                    }}
                  />
                </div>
              </div>
              <div style={{ fontSize: 9.5, color: 'var(--ink-muted)' }}>
                ※ Rollout 段差を避けるため Val 1-step Loss を監視
              </div>
            </div>
          )}

          {lrCfg.type === 'cosine' && hasMultiStages && (
            <div className="field-row" style={{ gap: 6 }}>
              <span className="field-label" style={{ whiteSpace: 'nowrap' }}>
                <TermTip
                  title="Cosine 減衰範囲"
                  tip="「全体通し」は全エポックで 1 本の Cosine 減衰を適用します（既定）。「ステージ別」は各 Rollout ステージ開始時に基準 LR × 倍率へ戻し、ステージ内で減衰させます（Warmup は第 1 ステージのみ）。"
                >
                  減衰範囲
                </TermTip>
              </span>
              <div className="seg-group" style={{ flex: 1 }}>
                {(
                  [
                    { id: 'global', label: '全体通し' },
                    { id: 'per_stage', label: 'ステージ別' },
                  ] as Array<{ id: LRStageDecayMode; label: string }>
                ).map((opt) => (
                  <button
                    key={opt.id}
                    id={`lr-decay-mode-${opt.id}`}
                    type="button"
                    className={`seg-btn ${lrCfg.stage_decay_mode === opt.id ? 'active' : ''}`}
                    style={{ fontSize: 10, padding: '2px 5px' }}
                    disabled={disabled}
                    onClick={() => patchSchedule({ stage_decay_mode: opt.id })}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Rollout Stage LR Multipliers */}
          {hasMultiStages && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 5, paddingTop: 6, borderTop: '1px dashed var(--border)' }}>
              <label style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, cursor: disabled ? 'default' : 'pointer' }}>
                <span className="field-label" style={{ margin: 0 }}>
                  <TermTip
                    title="ステージ別 LR 倍率"
                    tip="Rollout カリキュラムの各ステージで基準 LR に掛ける倍率です。多ステップ Rollout ほど勾配が大きくなりやすいため、後半ステージを 0.5× や 0.2× に落とすと安定しやすくなります。"
                  >
                    ステージ別 LR 倍率を使う
                  </TermTip>
                </span>
                <input
                  id="lr-use-stage-scales"
                  type="checkbox"
                  checked={lrCfg.use_stage_lr_scales}
                  disabled={disabled}
                  onChange={(e) => patchSchedule({ use_stage_lr_scales: e.target.checked })}
                  style={{ accentColor: 'var(--cobalt)', margin: 0 }}
                />
              </label>

              {lrCfg.use_stage_lr_scales && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: 6 }}>
                    <button
                      type="button"
                      className="btn-link"
                      style={{ fontSize: 9.5 }}
                      disabled={disabled}
                      onClick={() => applyScalePreset(stages.map(() => 1))}
                    >
                      均等 1×
                    </button>
                    <button
                      type="button"
                      className="btn-link"
                      style={{ fontSize: 9.5 }}
                      disabled={disabled}
                      onClick={() =>
                        applyScalePreset(
                          stages.map((_, i) =>
                            Number(Math.pow(0.5, i).toFixed(2))
                          )
                        )
                      }
                    >
                      緩やか
                    </button>
                    <button
                      type="button"
                      className="btn-link"
                      style={{ fontSize: 9.5 }}
                      disabled={disabled}
                      onClick={() =>
                        applyScalePreset(
                          stages.map((_, i) =>
                            i === 0 ? 1 : i === 1 ? 0.3 : i === 2 ? 0.1 : 0.05
                          )
                        )
                      }
                    >
                      強め
                    </button>
                  </div>

                  {stages.map((st, idx) => {
                    const sc = st.lr_scale ?? 1;
                    const effLr = trainCfg.learning_rate * sc;
                    return (
                      <div key={idx} className="stage-lr-row">
                        <span className="mono" style={{ fontSize: 10, color: 'var(--ink-secondary)', whiteSpace: 'nowrap' }}>
                          #{idx + 1} {st.steps}st ({st.epochs}ep/{st.steps * stepHours}h)
                        </span>
                        <label style={{ display: 'inline-flex', alignItems: 'center', gap: 2, fontSize: 10 }}>
                          <span style={{ color: 'var(--ink-muted)' }}>×</span>
                          <input
                            type="number"
                            className="input mono"
                            style={{ width: 52, padding: '1px 4px', fontSize: 10.5, textAlign: 'right' }}
                            min={0.01}
                            max={10}
                            step={0.1}
                            disabled={disabled}
                            value={sc}
                            onChange={(e) => setStageScale(idx, Number(e.target.value))}
                          />
                        </label>
                        <span className="mono" style={{ fontSize: 9.5, color: 'var(--ink-muted)', textAlign: 'right', whiteSpace: 'nowrap' }}>
                          = {formatLRCompact(effLr)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* Mini LR Preview SVG */}
          {preview && (
            <div className="lr-preview-box">
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 9.5, color: 'var(--ink-muted)' }}>
                <span>予定 LR 推移プレビュー</span>
                <span className="mono">
                  {lrCfg.type === 'plateau'
                    ? `上限 ${formatLRCompact(preview.maxLr)} / 下限 ${formatLRCompact(preview.floorLr)}`
                    : `${formatLRCompact(preview.minLr)}–${formatLRCompact(preview.maxLr)}`}
                </span>
              </div>
              {(() => {
                const w = 264;
                const h = 74;
                const padL = 38;
                const padR = 8;
                const padT = 12;
                const padB = 16;
                const iw = w - padL - padR;
                const ih = h - padT - padB;
                const yMax = Math.max(preview.maxLr * 1.08, 1e-9);
                const yMin = 0;
                const tx = (x: number) => padL + (x / Math.max(1e-6, preview.totalEpochs)) * iw;
                const ty = (y: number) => padT + ih - ((y - yMin) / Math.max(1e-12, yMax - yMin)) * ih;
                const pathD = preview.points
                  .map((p, i) => `${i === 0 ? 'M' : 'L'} ${tx(p.x).toFixed(1)} ${ty(p.y).toFixed(1)}`)
                  .join(' ');
                return (
                  <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
                    <line x1={padL} x2={w - padR} y1={padT} y2={padT} stroke="#e6ecf2" strokeWidth={0.8} />
                    <line x1={padL} x2={w - padR} y1={padT + ih} y2={padT + ih} stroke="#c2cdd8" strokeWidth={1} />
                    <line x1={padL} x2={padL} y1={padT} y2={padT + ih} stroke="#c2cdd8" strokeWidth={1} />
                    {lrCfg.type === 'plateau' && (
                      <line
                        x1={padL}
                        x2={w - padR}
                        y1={ty(preview.floorLr)}
                        y2={ty(preview.floorLr)}
                        stroke="#b4690e"
                        strokeWidth={0.9}
                        strokeDasharray="3 3"
                        opacity={0.75}
                      />
                    )}
                    {preview.stageBoundaries.map((b, idx) => {
                      const bx = tx(b.x);
                      return (
                        <g key={idx}>
                          <line
                            x1={bx}
                            x2={bx}
                            y1={padT}
                            y2={padT + ih}
                            stroke="#7c3aed"
                            strokeWidth={1}
                            strokeDasharray="2 2"
                            opacity={0.75}
                          />
                          <text
                            x={bx}
                            y={padT - 3}
                            textAnchor={bx > w - padR - 20 ? 'end' : 'middle'}
                            fontSize={7.8}
                            fontWeight={700}
                            fill="#7c3aed"
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {b.label}
                          </text>
                        </g>
                      );
                    })}
                    <path d={pathD} fill="none" stroke="#1565a8" strokeWidth={1.7} strokeLinejoin="round" />
                    <text x={padL - 3} y={padT + 4} textAnchor="end" fontSize={7.8} fill="#6b7d8e" fontFamily="JetBrains Mono, monospace">
                      {formatLRCompact(preview.maxLr)}
                    </text>
                    <text x={padL - 3} y={padT + ih} textAnchor="end" fontSize={7.8} fill="#6b7d8e" fontFamily="JetBrains Mono, monospace">
                      0
                    </text>
                    <text x={padL} y={h - 4} textAnchor="start" fontSize={7.8} fill="#6b7d8e" fontFamily="JetBrains Mono, monospace">
                      0
                    </text>
                    <text x={w - padR} y={h - 4} textAnchor="end" fontSize={7.8} fill="#6b7d8e" fontFamily="JetBrains Mono, monospace">
                      {preview.totalEpochs}ep
                    </text>
                  </svg>
                );
              })()}
              {lrCfg.type === 'plateau' && (
                <div style={{ fontSize: 9, color: 'var(--ink-muted)' }}>
                  ※ 実際の減衰タイミングは学習中の Val 1-step Loss 次第で変動（橙破線=下限）
                </div>
              )}
            </div>
          )}

          {/* Optimizer & Reproducibility */}
          <div style={{ paddingTop: 6, borderTop: '1px dashed var(--border)', display: 'flex', flexDirection: 'column', gap: 5 }}>
            <span style={{ fontSize: 10, fontWeight: 700, color: 'var(--ink-secondary)' }}>
              最適化 &amp; 再現性
            </span>
            <div className="train-adv-grid-3">
              <div className="field">
                <label className="field-label" htmlFor="opt-wd-input">
                  <TermTip
                    title="Weight Decay"
                    tip="AdamW の重み減衰係数。過学習を抑える正則化項で、既定値は 1e-4 です。"
                  >
                    WD
                  </TermTip>
                </label>
                <input
                  id="opt-wd-input"
                  type="number"
                  className="input mono"
                  style={{ fontSize: 10.5, padding: '2px 5px' }}
                  min={0}
                  max={1}
                  step={0.0001}
                  disabled={disabled}
                  value={weightDecay}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    onChange({ ...trainCfg, weight_decay: Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0 });
                  }}
                />
              </div>
              <div className="field">
                <label className="field-label" htmlFor="opt-clip-input">
                  <TermTip
                    title="Gradient Clipping"
                    tip="勾配ノルムの上限値。多ステップ Rollout 時の勾配爆発を防ぎます（0 で無効、既定 1.0）。"
                  >
                    Clip
                  </TermTip>
                </label>
                <input
                  id="opt-clip-input"
                  type="number"
                  className="input mono"
                  style={{ fontSize: 10.5, padding: '2px 5px' }}
                  min={0}
                  max={100}
                  step={0.5}
                  disabled={disabled}
                  value={gradClip}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    onChange({ ...trainCfg, grad_clip: Number.isFinite(v) ? Math.max(0, Math.min(100, v)) : 0 });
                  }}
                />
              </div>
              <div className="field">
                <label className="field-label" htmlFor="opt-seed-input">
                  <TermTip
                    title="乱数シード (Seed)"
                    tip="重み初期化とミニバッチ順序の乱数シード。同じモデル・データ・設定なら再現性のある比較ができます。"
                  >
                    Seed
                  </TermTip>
                </label>
                <input
                  id="opt-seed-input"
                  type="number"
                  className="input mono"
                  style={{ fontSize: 10.5, padding: '2px 5px' }}
                  min={0}
                  max={999999}
                  step={1}
                  disabled={disabled}
                  value={seed}
                  onChange={(e) => {
                    const v = Math.trunc(Number(e.target.value));
                    onChange({ ...trainCfg, seed: Number.isFinite(v) ? Math.max(0, Math.min(999999, v)) : 42 });
                  }}
                />
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
