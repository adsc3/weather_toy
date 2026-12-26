import { useState } from 'react';
import { Check, ChevronDown, ChevronRight, Pencil, RotateCcw, Sliders, X } from 'lucide-react';
import {
  buildLRChartSeriesPoints,
  formatLRCompact,
  formatOptimizerSummary,
  summarizeLRSchedule,
} from '../../engine/lrSchedule';
import {
  buildLossStageMarkers,
  formatRolloutSchedule,
  summarizeLossConfig,
  type ModelIR,
  type SavedRunMeta,
} from '../../types/modelIr';
import { HelpTip } from '../HelpTip';
import { LineChart } from '../MetricChart';
import { formatFeaturesList, runDisplayName } from './verifyUtils';

interface RunExperimentInspectorProps {
  activeMeta: SavedRunMeta;
  expanded: boolean;
  onToggleExpanded: () => void;
  onRenameRun: (runId: string, nextName: string) => Promise<boolean>;
  onSaveRunNote: (runId: string, note: string) => Promise<boolean>;
  onLoadModelToEditor: (ir: ModelIR) => void;
  onRestoreExperimentToTrain: (meta: SavedRunMeta) => void;
}

export function RunExperimentInspector({
  activeMeta,
  expanded,
  onToggleExpanded,
  onRenameRun,
  onSaveRunNote,
  onLoadModelToEditor,
  onRestoreExperimentToTrain,
}: RunExperimentInspectorProps) {
  const [editingName, setEditingName] = useState(false);
  const [editingNameVal, setEditingNameVal] = useState(activeMeta.run_name ?? '');
  const [noteDraft, setNoteDraft] = useState<string>(activeMeta.run_note ?? '');
  const [savingNote, setSavingNote] = useState(false);
  const [showCustomLossCode, setShowCustomLossCode] = useState(false);
  const [lossLogScale, setLossLogScale] = useState(false);
  const [lossViewMode, setLossViewMode] = useState<'both' | 'kstep' | '1step'>('both');
  const [lossChartTab, setLossChartTab] = useState<'loss' | 'lr'>('loss');

  const feats = formatFeaturesList(activeMeta);
  const dc = activeMeta.dataset_config;
  const tc = activeMeta.train_config;
  const lossLabel =
    activeMeta.loss_summary ||
    summarizeLossConfig(tc?.loss_config, tc?.loss_type);
  const lossHist = activeMeta.loss_history ?? [];
  const macroBlocks = activeMeta.ir
    ? activeMeta.ir.macro_graph.nodes
        .filter((n) => n.op === 'Subgraph' || n.op === 'RepeatBlock')
        .map((n) =>
          n.op === 'RepeatBlock'
            ? `${String(n.params.ref ?? n.id)}×${String(n.params.repeat ?? 1)}`
            : String(n.params.ref ?? n.id)
        )
    : [];
  const customCode =
    tc?.loss_config?.mode === 'custom' ? tc.loss_config.custom_code : '';

  const handleRenameSubmit = async () => {
    const ok = await onRenameRun(activeMeta.run_id, editingNameVal);
    if (ok) setEditingName(false);
  };

  const handleSaveNote = async () => {
    setSavingNote(true);
    await onSaveRunNote(activeMeta.run_id, noteDraft);
    setSavingNote(false);
  };

  return (
    <section className="surface-panel" id="run-inspector-panel">
      <div
        className="panel-header run-inspector-header"
        style={{
          cursor: 'pointer',
          borderBottom: expanded ? undefined : 'none',
          gap: 10,
          alignItems: 'center',
        }}
        onClick={onToggleExpanded}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: 4, flex: 1, minWidth: 0 }}>
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', minWidth: 0 }}>
            <span style={{ display: 'inline-flex', alignItems: 'center', color: 'var(--ink-secondary)' }}>
              {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
            </span>
            <h2>
              Run 実験設定インスペクタ —{' '}
              <span className="mono">{runDisplayName(activeMeta)}</span>
            </h2>
            <span className="mono" style={{ fontSize: 10.5, color: 'var(--ink-muted)' }}>
              ({activeMeta.run_name ? `${activeMeta.model_name} · ` : ''}{activeMeta.run_id})
            </span>
            <span onClick={(e) => e.stopPropagation()} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              {editingName ? (
                <>
                  <input
                    type="text"
                    className="input"
                    style={{ fontSize: 11, padding: '2px 6px', width: 170 }}
                    placeholder={`実験名（空欄で ${activeMeta.model_name}）`}
                    value={editingNameVal}
                    autoFocus
                    onChange={(e) => setEditingNameVal(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleRenameSubmit();
                      else if (e.key === 'Escape') setEditingName(false);
                    }}
                  />
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    style={{ padding: '2px 6px' }}
                    onClick={handleRenameSubmit}
                  >
                    <Check size={11} />
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    style={{ padding: '2px 4px' }}
                    onClick={() => setEditingName(false)}
                  >
                    <X size={11} />
                  </button>
                </>
              ) : (
                <button
                  type="button"
                  className="btn-icon-subtle"
                  title="実験名を変更"
                  onClick={() => {
                    setEditingNameVal(activeMeta.run_name ?? '');
                    setEditingName(true);
                  }}
                >
                  <Pencil size={11} />
                </button>
              )}
            </span>
          </div>
          {!expanded && (
            <span className="mono run-inspector-collapsed-meta">
              {(activeMeta.total_params / 1e3).toFixed(0)}K params · {tc.epochs}ep · Loss: {lossLabel}
              {activeMeta.run_note ? ` · メモ: ${activeMeta.run_note}` : ''}
            </span>
          )}
        </div>
        <div
          style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center', justifyContent: 'flex-end', flexShrink: 0 }}
          onClick={(e) => e.stopPropagation()}
        >
          {activeMeta.ir && (
            <>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => onLoadModelToEditor(activeMeta.ir!)}
              >
                <Sliders size={11} />
                Editor へ読込
              </button>
              <button
                type="button"
                className="btn btn-sm btn-teal"
                onClick={() => onRestoreExperimentToTrain(activeMeta)}
              >
                <RotateCcw size={11} />
                Train へ復元
              </button>
            </>
          )}
          <button
            id="btn-toggle-run-inspector"
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={onToggleExpanded}
          >
            {expanded ? '折りたたむ' : '設定・Loss推移を表示'}
          </button>
        </div>
      </div>
      {expanded && (
      <div className="surface-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <div className="run-inspector-grid">
          {/* Column 1: Model Structure & Note */}
          <div className="inspector-box">
            <div className="inspector-title">モデル構造</div>
            <div className="inspector-kv">
              <span>モデル名</span>
              <strong className="mono">{activeMeta.model_name}</strong>
            </div>
            <div className="inspector-kv">
              <span>パラメータ / LN</span>
              <strong className="mono">
                {activeMeta.total_params.toLocaleString()} · {activeMeta.ln_style.toUpperCase()}
              </strong>
            </div>
            <div className="inspector-kv">
              <span>Head / Padding</span>
              <strong className="mono">
                {activeMeta.head_mode} · {activeMeta.pad_modes.length ? activeMeta.pad_modes.join(', ') : 'N/A'}
              </strong>
            </div>
            {macroBlocks.length > 0 && (
              <div className="inspector-kv">
                <span>Macro ブロック</span>
                <strong className="mono" style={{ fontSize: 10 }}>{macroBlocks.join(' → ')}</strong>
              </div>
            )}
            <div style={{ display: 'flex', gap: 4, marginTop: 6 }}>
              <input
                id="verify-run-note-input"
                type="text"
                className="input"
                style={{ fontSize: 11, padding: '3px 6px' }}
                placeholder="実験メモを記録..."
                value={noteDraft}
                onChange={(e) => setNoteDraft(e.target.value)}
              />
              <button
                id="btn-save-run-note"
                type="button"
                className="btn btn-sm"
                disabled={savingNote}
                onClick={handleSaveNote}
              >
                <Check size={11} />
                保存
              </button>
            </div>
          </div>

          {/* Column 2: Dataset & Features */}
          <div className="inspector-box">
            <div className="inspector-title">データセット &amp; 入力特徴量</div>
            <div className="inspector-kv">
              <span>データパック</span>
              <strong className="mono">{activeMeta.pack_id}</strong>
            </div>
            <div className="inspector-kv">
              <span>予報変数 / 履歴</span>
              <strong className="mono">
                {activeMeta.variables.join(', ')} (H={dc?.history_steps ?? 2}, {dc?.step_hours ?? 6}h)
              </strong>
            </div>
            {dc && (
              <div className="inspector-kv">
                <span>期間分割</span>
                <strong className="mono">
                  {dc.start_year}–{dc.train_end_year} / Val {dc.val_year} / Test &gt;{dc.val_year}
                </strong>
              </div>
            )}
            <div className="inspector-kv">
              <span>Static 静的場</span>
              <strong className="mono">{feats.staticStr}</strong>
            </div>
            <div className="inspector-kv">
              <span>Forcing 強制力</span>
              <strong className="mono">{feats.forcingStr}</strong>
            </div>
          </div>

          {/* Column 3: Training & Loss */}
          <div className="inspector-box">
            <div className="inspector-title">学習設定 &amp; 損失関数</div>
            <div className="inspector-kv">
              <span>Epochs / Batch / LR</span>
              <strong className="mono">
                {tc.epochs}ep · B={tc.batch_size} · lr={formatLRCompact(tc.learning_rate)}
              </strong>
            </div>
            <div className="inspector-kv">
              <span>LR スケジュール</span>
              <strong className="mono" style={{ fontSize: 10 }}>
                {activeMeta.lr_summary || summarizeLRSchedule(tc)}
              </strong>
            </div>
            <div className="inspector-kv">
              <span>Rollout</span>
              <strong className="mono">
                {formatRolloutSchedule(tc)}
              </strong>
            </div>
            <div className="inspector-kv">
              <span>最適化 / Seed</span>
              <strong className="mono" style={{ fontSize: 10 }}>
                {formatOptimizerSummary(tc)}
              </strong>
            </div>
            <div className="inspector-kv">
              <span>Device / 時間</span>
              <strong className="mono">
                {activeMeta.device} ({activeMeta.duration_sec}s)
              </strong>
            </div>
            <div className="inspector-kv">
              <span>Loss 配合</span>
              <strong className="mono" style={{ fontSize: 10 }}>{lossLabel}</strong>
            </div>
            {customCode && (
              <button
                type="button"
                className="btn-link"
                style={{ alignSelf: 'flex-start', marginTop: 2 }}
                onClick={() => setShowCustomLossCode((v) => !v)}
              >
                {showCustomLossCode ? 'カスタム Loss コードを隠す' : 'カスタム Loss Python コードを表示'}
              </button>
            )}
          </div>
        </div>

        {showCustomLossCode && customCode && (
          <pre className="code-pre" style={{ maxHeight: 200, borderRadius: 6, margin: 0 }}>
            {customCode}
          </pre>
        )}

        {/* Saved Train / Val Loss curve with rollout stage markers & parallel 1-step / LR tracking */}
        {lossHist.length > 0 && (() => {
          const lastItem = lossHist[lossHist.length - 1];
          const stageMarkers = buildLossStageMarkers(lossHist);
          const hasMultiStep = lossHist.some(
            (p) => (p.rollout_steps ?? 1) > 1 || (p.stage && !p.stage.startsWith('1-step'))
          );
          const has1Step = lossHist.some((p) => p.val_loss_1step !== undefined);
          const hasLrData = lossHist.some((p) => p.lr !== undefined && p.lr !== null);
          const showLrView = lossChartTab === 'lr' && hasLrData;
          const show1StepToggle = !showLrView && hasMultiStep && has1Step;

          const lrSeriesData = showLrView
            ? buildLRChartSeriesPoints(
                lossHist.map((p) => ({
                  epoch: p.epoch,
                  lr: p.lr,
                  lrStart: p.lr_start,
                }))
              )
            : null;

          const savedSeries =
            show1StepToggle && lossViewMode === '1step'
              ? [
                  { name: 'Train (1-step)', color: '#0e7c7b', values: lossHist.map((p) => p.train_loss_1step ?? p.train_loss), width: 2 },
                  { name: 'Val (1-step)', color: '#7c3aed', values: lossHist.map((p) => p.val_loss_1step ?? p.val_loss), dashed: true, width: 2 },
                ]
              : show1StepToggle && lossViewMode === 'both'
              ? [
                  { name: 'Train (k-step)', color: '#1565a8', values: lossHist.map((p) => p.train_loss), width: 2 },
                  { name: 'Val (k-step)', color: '#b4690e', values: lossHist.map((p) => p.val_loss), dashed: true, width: 2 },
                  { name: 'Val (1-step)', color: '#0e7c7b', values: lossHist.map((p) => p.val_loss_1step ?? p.val_loss), width: 1.6 },
                  { name: 'Train (1-step)', color: '#64a6a5', values: lossHist.map((p) => p.train_loss_1step ?? p.train_loss), dashed: true, width: 1.3 },
                ]
              : [
                  { name: hasMultiStep ? 'Train (k-step)' : 'Train Loss', color: '#1565a8', values: lossHist.map((p) => p.train_loss), width: 2 },
                  { name: hasMultiStep ? 'Val (k-step)' : 'Val Loss', color: '#b4690e', values: lossHist.map((p) => p.val_loss), dashed: true, width: 2 },
                ];

          return (
            <div style={{ borderTop: '1px solid var(--border)', paddingTop: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, marginBottom: 4, flexWrap: 'wrap' }}>
                <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                  <span style={{ fontSize: 11, fontWeight: 600, color: 'var(--ink-secondary)' }}>
                    {showLrView
                      ? `学習時の LR 推移（全 ${lossHist.length} epoch · 最終 ${lastItem.lr !== undefined ? formatLRCompact(lastItem.lr) : '—'}）`
                      : `学習時の Loss 推移（全 ${lossHist.length} epoch · 最終 T:${lastItem.train_loss.toPrecision(3)} / V:${lastItem.val_loss.toPrecision(3)}`}
                    {!showLrView && show1StepToggle && lastItem.val_loss_1step !== undefined && (
                      <span style={{ color: 'var(--teal)', marginLeft: 4 }}>
                        · 1st V:{lastItem.val_loss_1step.toPrecision(3)}
                      </span>
                    )}
                    {!showLrView && '）'}
                  </span>
                  <HelpTip title={showLrView ? 'LR 推移の見方' : 'Loss 推移の見方'} align="left">
                    {showLrView
                      ? '各エポックのバッチ単位更新における開始・終了 LR をプロットしています。紫の縦破線は Rollout ステップ数の切替点です。'
                      : <>紫の縦破線（<code className="mono">→ 2-step</code> 等）は Rollout ステップ数の切替点です。k-step Loss はステップ数増加で段差状に跳ねますが、1-step Loss を使うと1ステップ精度の連続的な変化を確認できます。</>}
                  </HelpTip>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                  {hasLrData && (
                    <div className="seg-group">
                      <button
                        type="button"
                        className={`seg-btn ${!showLrView ? 'active' : ''}`}
                        style={{ padding: '2px 6px', fontSize: 10 }}
                        onClick={() => setLossChartTab('loss')}
                      >
                        Loss
                      </button>
                      <button
                        type="button"
                        className={`seg-btn ${showLrView ? 'active' : ''}`}
                        style={{ padding: '2px 6px', fontSize: 10 }}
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
                        style={{ padding: '2px 5px', fontSize: 10 }}
                        onClick={() => setLossViewMode('both')}
                      >
                        両方
                      </button>
                      <button
                        type="button"
                        className={`seg-btn ${lossViewMode === 'kstep' ? 'active' : ''}`}
                        style={{ padding: '2px 5px', fontSize: 10 }}
                        onClick={() => setLossViewMode('kstep')}
                      >
                        k-step
                      </button>
                      <button
                        type="button"
                        className={`seg-btn ${lossViewMode === '1step' ? 'active' : ''}`}
                        style={{ padding: '2px 5px', fontSize: 10 }}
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
                      style={{ padding: '2px 6px', fontSize: 10 }}
                      onClick={() => setLossLogScale(false)}
                    >
                      Linear
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${lossLogScale ? 'active' : ''}`}
                      style={{ padding: '2px 6px', fontSize: 10 }}
                      onClick={() => setLossLogScale(true)}
                    >
                      Log
                    </button>
                  </div>
                </div>
              </div>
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
                  height={152}
                />
              ) : (
                <LineChart
                  xValues={lossHist.map((p) => p.epoch)}
                  series={savedSeries}
                  xLabel="Epoch"
                  yLabel="Loss"
                  logY={lossLogScale}
                  vMarkers={stageMarkers}
                  height={152}
                />
              )}
            </div>
          );
        })()}
      </div>
      )}
    </section>
  );
}
