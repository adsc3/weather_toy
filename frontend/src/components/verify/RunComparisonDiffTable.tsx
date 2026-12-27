import {
  formatLRCompact,
  formatOptimizerSummary,
  summarizeLRSchedule,
} from '../../engine/lrSchedule';
import {
  formatRolloutSchedule,
  summarizeLossConfig,
  type SavedRunMeta,
} from '../../types/modelIr';
import {
  COMPARE_COLORS,
  formatFeaturesList,
  formatHistorySteps,
  runChartLabel,
} from './verifyUtils';

interface RunComparisonDiffTableProps {
  comparedMetas: SavedRunMeta[];
}

export function RunComparisonDiffTable({ comparedMetas }: RunComparisonDiffTableProps) {
  if (comparedMetas.length < 2) return null;

  const rows: Array<{ label: string; values: string[] }> = [
    { label: 'モデル名', values: comparedMetas.map((m) => m.model_name) },
    { label: '解像度', values: comparedMetas.map((m) => m.dataset_config?.resolution ?? '64x32') },
    { label: 'メモ', values: comparedMetas.map((m) => m.run_note || '—') },
    { label: '入力ステップ数', values: comparedMetas.map((m) => formatHistorySteps(m)) },
    { label: 'パラメータ数', values: comparedMetas.map((m) => `${(m.total_params / 1e3).toFixed(1)}K`) },
    { label: 'LN / Head / Pad', values: comparedMetas.map((m) => `${(m.ln_style ?? 'pre').toUpperCase()} / ${m.head_mode ?? 'delta'} / ${(m.pad_modes ?? []).join(',') || 'N/A'}`) },
    { label: 'Static 特徴量', values: comparedMetas.map((m) => formatFeaturesList(m).staticStr) },
    { label: 'Forcing 特徴量', values: comparedMetas.map((m) => formatFeaturesList(m).forcingStr) },
    { label: 'Loss 配合', values: comparedMetas.map((m) => m.loss_summary || summarizeLossConfig(m.train_config?.loss_config, m.train_config?.loss_type)) },
    { label: 'Epochs / Batch / LR', values: comparedMetas.map((m) => `${m.train_config.epochs}ep / B=${m.train_config.batch_size} / lr=${formatLRCompact(m.train_config.learning_rate)}`) },
    { label: 'LR スケジュール', values: comparedMetas.map((m) => m.lr_summary || summarizeLRSchedule(m.train_config)) },
    { label: 'WD / Clip / Seed', values: comparedMetas.map((m) => formatOptimizerSummary(m.train_config)) },
    { label: 'Rollout カリキュラム', values: comparedMetas.map((m) => formatRolloutSchedule(m.train_config)) },
    { label: '72h RMSE / ACC', values: comparedMetas.map((m) => `${m.headline.rmse_72h} ${m.headline.unit} · ACC ${m.headline.acc_72h.toFixed(3)}`) },
  ];

  return (
    <section className="surface-panel" id="run-diff-panel">
      <div className="panel-header">
        <h2>比較中の Run 設定差分（Diff ハイライト）</h2>
        <span style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
          条件が異なる項目をハイライト表示
        </span>
      </div>
      <div className="surface-body" style={{ padding: 0, overflowX: 'auto' }}>
        <table className="region-table">
          <thead>
            <tr>
              <th>項目</th>
              {comparedMetas.map((m, i) => (
                <th key={m.run_id} className="mono" style={{ textAlign: 'left' }} title={m.run_id}>
                  <span style={{ color: COMPARE_COLORS[i % COMPARE_COLORS.length] }}>●</span>{' '}
                  {runChartLabel(m)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const isDiff = new Set(row.values).size > 1;
              return (
                <tr key={row.label} className={isDiff ? 'diff-row-highlight' : ''}>
                  <td style={{ fontWeight: isDiff ? 700 : 500 }}>
                    {row.label}
                    {isDiff && <span className="diff-tag">DIFF</span>}
                  </td>
                  {row.values.map((val, vi) => (
                    <td key={vi} className="mono" style={{ textAlign: 'left', fontSize: 10.5 }}>
                      {val}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
