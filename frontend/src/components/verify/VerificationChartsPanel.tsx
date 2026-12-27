import { useState } from 'react';
import {
  alignLeadSeries,
  computeScoreDiff,
  computeSpectrumDiffDb,
  resolveRegionalReport,
  type ResolvedRegionalReport,
} from '../../engine/verificationDiff';
import {
  REGION_OPTIONS,
  type RegionKey,
  type SavedRunMeta,
  type VerificationLeadBlock,
  type VerificationReport,
  type VerificationVarReport,
} from '../../types/modelIr';
import { HelpTip } from '../HelpTip';
import { LineChart } from '../MetricChart';
import { runChartLabel, type ComparedRunEntry } from './verifyUtils';

interface VerificationChartsPanelProps {
  activeVer: VerificationReport;
  activeMeta?: SavedRunMeta;
  varReport: VerificationVarReport;
  leadBlock?: VerificationLeadBlock;
  targetVar: string;
  activeRegion: RegionKey;
  spatialLead: number;
  hasCompare: boolean;
  allComparedRuns: ComparedRunEntry[];
  effectiveDiffTarget: ComparedRunEntry | null;
  effectiveDiffBase: ComparedRunEntry | null;
  activeRegional: ResolvedRegionalReport;
  baseRegional: ResolvedRegionalReport | null;
}

export function VerificationChartsPanel({
  activeVer,
  activeMeta,
  varReport,
  leadBlock,
  targetVar,
  activeRegion,
  spatialLead,
  hasCompare,
  allComparedRuns,
  effectiveDiffTarget,
  effectiveDiffBase,
  activeRegional,
  baseRegional,
}: VerificationChartsPanelProps) {
  const [chartTab, setChartTab] = useState<'rmse' | 'acc' | 'bias' | 'activity' | 'spec'>('rmse');
  const [curveMode, setCurveMode] = useState<'abs' | 'diff' | 'rel'>('abs');

  const activeRegionMeta = REGION_OPTIONS.find((r) => r.key === activeRegion) ?? REGION_OPTIONS[0];
  const targetId = effectiveDiffTarget?.id ?? activeMeta?.run_id ?? null;
  const baseId = effectiveDiffBase?.id ?? null;

  const formatSeriesName = (run: ComparedRunEntry, prefix = '', suffix = ''): string => {
    const base = runChartLabel(run.meta);
    const tag =
      hasCompare && run.id === targetId
        ? ' [対象]'
        : hasCompare && run.id === baseId
          ? ' [基準]'
          : '';
    return `${prefix}${base}${tag}${suffix}`;
  };

  const effCurveMode: 'abs' | 'diff' | 'rel' = !hasCompare
    ? 'abs'
    : curveMode === 'rel' && chartTab !== 'rmse'
      ? 'diff'
      : curveMode;
  const isDiffCurve = effCurveMode !== 'abs' && Boolean(effectiveDiffBase) && Boolean(baseRegional);
  const nonBaseRuns = effectiveDiffBase
    ? allComparedRuns.filter((r) => r.id !== effectiveDiffBase.id)
    : [];
  const baseLabel = effectiveDiffBase ? runChartLabel(effectiveDiffBase.meta) : '';

  const buildRegionalDiffSeries = (
    pickVals: (rep: ResolvedRegionalReport) => number[] | null,
    relativePct = false
  ): { xValues: number[]; series: Array<{ name: string; color: string; values: number[]; width?: number; dashed?: boolean }> } => {
    if (!effectiveDiffBase || !baseRegional) return { xValues: [], series: [] };
    const baseVals = pickVals(baseRegional);
    if (!baseVals || baseVals.length === 0) return { xValues: [], series: [] };
    let xOut: number[] = [];
    const sOut: Array<{ name: string; color: string; values: number[]; width?: number; dashed?: boolean }> = [];
    for (const run of nonBaseRuns) {
      const rRep = resolveRegionalReport(run.ver, run.vr, activeRegion);
      const rVals = pickVals(rRep);
      if (!rVals || rVals.length === 0) continue;
      const aligned = alignLeadSeries(rRep.leadHours, rVals, baseRegional.leadHours, baseVals);
      if (aligned.leads.length === 0) continue;
      if (xOut.length === 0 || aligned.leads.length < xOut.length) xOut = aligned.leads;
      sOut.push({
        name: `${runChartLabel(run.meta)}${run.id === targetId ? ' [対象]' : ''} − ${baseLabel}`,
        color: run.color,
        values: computeScoreDiff(aligned.a, aligned.b, relativePct),
        width: run.id === targetId ? 2.6 : 1.9,
      });
    }
    return { xValues: xOut, series: sOut };
  };

  const allRegionalRuns = allComparedRuns.map((c) => ({
    ...c,
    rep: resolveRegionalReport(c.ver, c.vr, activeRegion),
  }));

  const specBaseBlock = effectiveDiffBase?.vr.by_lead[String(spatialLead)];

  return (
    <section className="surface-panel" id="verify-curves-panel">
      <div className="panel-header">
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <h2>
            {chartTab === 'spec'
              ? `東西パワースペクトル (+${spatialLead}h) — ${targetVar} (${varReport.unit})`
              : `リードタイム別検証カーブ — ${targetVar} (${varReport.unit}) · ${activeRegionMeta.shortLabel} · ${activeVer.n_inits} 事例平均`}
          </h2>
          <HelpTip
            title={
              chartTab === 'rmse'
                ? '診断ガイド: RMSE'
                : chartTab === 'acc'
                ? '診断ガイド: ACC'
                : chartTab === 'bias'
                ? '診断ガイド: Mean Bias（系統誤差）'
                : chartTab === 'activity'
                ? '診断ガイド: Activity Ratio（活動度）'
                : '診断ガイド: 東西パワースペクトル'
            }
            align="left"
          >
            {chartTab === 'rmse' && '気候値と持続予報の2本のベースラインと比較。差分モードでは負 (0 未満) が基準 Run より改善を示します。'}
            {chartTab === 'acc' && 'WeatherBench 2 標準の緯度重み付きアノマリー相関係数（気候値を使用）。差分モードでは正 (0 超) が基準 Run より改善を示します。'}
            {chartTab === 'bias' && '予測値 − 真値 の面積重み付き平均（系統的な過大+/過小-バイアス）。差分モードは 対象 − 基準 のバイアス差を示します。'}
            {chartTab === 'activity' && 'Activity Ratio = 予測偏差の空間標準偏差 ÷ 真値偏差の空間標準偏差。1.0 が理想で、0.7 を切ると平均化によるぼやけが強い状態です。'}
            {chartTab === 'spec' && '中高緯度帯 (28–62°) の東西フーリエパワースペクトル。差分 (dB) モードでは 10·log10(対象/基準) と ERA5 真値/基準 の差を比較でき、真値曲線に近いほど再現度が高いことを示します。'}
          </HelpTip>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          {hasCompare && (
            <div className="seg-group" id="verify-curve-mode-seg">
              <button
                id="vmode-abs"
                type="button"
                className={`seg-btn ${effCurveMode === 'abs' ? 'active' : ''}`}
                style={{ padding: '3px 7px', fontSize: 10.5 }}
                onClick={() => setCurveMode('abs')}
              >
                絶対値
              </button>
              <button
                id="vmode-diff"
                type="button"
                className={`seg-btn ${effCurveMode === 'diff' ? 'active' : ''}`}
                style={{ padding: '3px 7px', fontSize: 10.5 }}
                onClick={() => setCurveMode('diff')}
              >
                {chartTab === 'spec' ? '差分 (dB)' : '差分 (Δ)'}
              </button>
              {chartTab === 'rmse' && (
                <button
                  id="vmode-rel"
                  type="button"
                  className={`seg-btn ${effCurveMode === 'rel' ? 'active' : ''}`}
                  style={{ padding: '3px 7px', fontSize: 10.5 }}
                  onClick={() => setCurveMode('rel')}
                >
                  変化率 (%)
                </button>
              )}
            </div>
          )}
          <div className="seg-group">
            <button
              id="vtab-rmse"
              type="button"
              className={`seg-btn ${chartTab === 'rmse' ? 'active' : ''}`}
              onClick={() => setChartTab('rmse')}
            >
              RMSE
            </button>
            <button
              id="vtab-acc"
              type="button"
              className={`seg-btn ${chartTab === 'acc' ? 'active' : ''}`}
              onClick={() => setChartTab('acc')}
            >
              ACC
            </button>
            <button
              id="vtab-bias"
              type="button"
              className={`seg-btn ${chartTab === 'bias' ? 'active' : ''}`}
              onClick={() => setChartTab('bias')}
            >
              Bias
            </button>
            <button
              id="vtab-activity"
              type="button"
              className={`seg-btn ${chartTab === 'activity' ? 'active' : ''}`}
              onClick={() => setChartTab('activity')}
            >
              Activity
            </button>
            <button
              id="vtab-spec"
              type="button"
              className={`seg-btn ${chartTab === 'spec' ? 'active' : ''}`}
              onClick={() => setChartTab('spec')}
            >
              スペクトル (+{spatialLead}h)
            </button>
          </div>
        </div>
      </div>
      <div className="surface-body" style={{ padding: '10px 14px' }}>
        {chartTab === 'rmse' && !isDiffCurve && (
          <LineChart
            xValues={activeRegional.leadHours}
            series={[
              ...allRegionalRuns.map((c) => {
                const aligned = alignLeadSeries(activeRegional.leadHours, activeRegional.model_rmse, c.rep.leadHours, c.rep.model_rmse);
                return {
                  name: formatSeriesName(c),
                  color: c.color,
                  values: aligned.leads.length === activeRegional.leadHours.length ? aligned.b : c.rep.model_rmse,
                  width: c.id === targetId ? 2.6 : c.id === baseId ? 2.2 : 1.8,
                };
              }),
              { name: '持続予報 (Persistence)', color: '#b4690e', values: activeRegional.persistence_rmse, dashed: true },
              { name: '気候値 (Climatology)', color: '#6b7d8e', values: activeRegional.climatology_rmse, dashed: true, width: 1.5 },
            ]}
            xLabel="予報リードタイム (hours)"
            yLabel={`RMSE (${varReport.unit})`}
            yMin={0}
            height={208}
          />
        )}
        {chartTab === 'rmse' && isDiffCurve && (() => {
          const isRel = effCurveMode === 'rel';
          const diff = buildRegionalDiffSeries((r) => r.model_rmse, isRel);
          return diff.series.length > 0 ? (
            <LineChart
              xValues={diff.xValues}
              series={diff.series}
              xLabel="予報リードタイム (hours)"
              yLabel={isRel ? 'Δ RMSE (%)' : `Δ RMSE (${varReport.unit})`}
              thresholdY={{ value: 0, label: '0 (負 = 基準より改善)', color: '#0f2233' }}
              height={208}
            />
          ) : (
            <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', padding: 12 }}>
              共通するリードタイムがないため差分を描画できません。
            </div>
          );
        })()}

        {chartTab === 'acc' && !isDiffCurve && (
          <LineChart
            xValues={activeRegional.leadHours}
            series={[
              ...allRegionalRuns.map((c) => {
                const aligned = alignLeadSeries(activeRegional.leadHours, activeRegional.model_acc, c.rep.leadHours, c.rep.model_acc);
                return {
                  name: formatSeriesName(c),
                  color: c.color,
                  values: aligned.leads.length === activeRegional.leadHours.length ? aligned.b : c.rep.model_acc,
                  width: c.id === targetId ? 2.6 : c.id === baseId ? 2.2 : 1.8,
                };
              }),
              ...(activeRegional.persistence_acc.length > 0
                ? [{ name: '持続予報 (Persistence)', color: '#b4690e', values: activeRegional.persistence_acc, dashed: true }]
                : []),
            ]}
            xLabel="予報リードタイム (hours)"
            yLabel="ACC"
            yMin={0}
            yMax={1}
            thresholdY={{ value: 0.6, label: 'ACC = 0.6（実用スキル限界）', color: '#0e7c7b' }}
            height={208}
          />
        )}
        {chartTab === 'acc' && isDiffCurve && (() => {
          const diff = buildRegionalDiffSeries((r) => r.model_acc, false);
          return diff.series.length > 0 ? (
            <LineChart
              xValues={diff.xValues}
              series={diff.series}
              xLabel="予報リードタイム (hours)"
              yLabel="Δ ACC"
              thresholdY={{ value: 0, label: '0 (正 = 基準より改善)', color: '#0f2233' }}
              height={208}
            />
          ) : (
            <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', padding: 12 }}>
              共通するリードタイムがないため差分を描画できません。
            </div>
          );
        })()}

        {chartTab === 'bias' && !isDiffCurve && (
          <LineChart
            xValues={activeRegional.leadHours}
            series={allRegionalRuns.map((c) => {
              const aligned = alignLeadSeries(activeRegional.leadHours, activeRegional.model_bias, c.rep.leadHours, c.rep.model_bias);
              return {
                name: formatSeriesName(c, 'Bias: '),
                color: c.color,
                values: aligned.leads.length === activeRegional.leadHours.length ? aligned.b : c.rep.model_bias,
                dashed: hasCompare && c.id === baseId,
                width: c.id === targetId ? 2.5 : c.id === baseId ? 2.1 : 1.8,
              };
            })}
            xLabel="予報リードタイム (hours)"
            yLabel={`Bias (${varReport.unit})`}
            thresholdY={{ value: 0, label: '0 (無バイアス)', color: '#0f2233' }}
            height={208}
          />
        )}
        {chartTab === 'bias' && isDiffCurve && (() => {
          const diff = buildRegionalDiffSeries((r) => r.model_bias, false);
          return diff.series.length > 0 ? (
            <LineChart
              xValues={diff.xValues}
              series={diff.series}
              xLabel="予報リードタイム (hours)"
              yLabel={`Δ Bias (${varReport.unit})`}
              thresholdY={{ value: 0, label: '0 (基準と同等)', color: '#0f2233' }}
              height={208}
            />
          ) : (
            <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', padding: 12 }}>
              共通するリードタイムがないため差分を描画できません。
            </div>
          );
        })()}

        {chartTab === 'activity' && !isDiffCurve && (
          activeRegional.activity_ratio ? (
            <LineChart
              xValues={activeRegional.leadHours}
              series={allRegionalRuns
                .filter((c) => c.rep.activity_ratio && c.rep.activity_ratio.length > 0)
                .map((c) => ({
                  name: formatSeriesName(c, 'Activity: '),
                  color: c.color,
                  values: c.rep.activity_ratio!,
                  dashed: hasCompare && c.id === baseId,
                  width: c.id === targetId ? 2.5 : c.id === baseId ? 2.1 : 1.8,
                }))}
              xLabel="予報リードタイム (hours)"
              yLabel="Activity Ratio"
              yMin={0}
              yMax={1.35}
              thresholdY={{ value: 1.0, label: '理想値 1.0', color: '#1565a8' }}
              height={208}
            />
          ) : (
            <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', padding: 12 }}>
              旧検証データには {activeRegionMeta.label} の Activity Ratio 曲線が保存されていません。左下の「詳細 → 再検証」を実行してください。
            </div>
          )
        )}
        {chartTab === 'activity' && isDiffCurve && (() => {
          const diff = buildRegionalDiffSeries((r) => r.activity_ratio, false);
          return diff.series.length > 0 ? (
            <LineChart
              xValues={diff.xValues}
              series={diff.series}
              xLabel="予報リードタイム (hours)"
              yLabel="Δ Activity Ratio"
              thresholdY={{ value: 0, label: '0 (基準と同等)', color: '#0f2233' }}
              height={208}
            />
          ) : (
            <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', padding: 12 }}>
              この領域の Activity Ratio 差分を計算するには、比較対象 Run の再検証が必要です。
            </div>
          );
        })()}

        {chartTab === 'spec' && leadBlock && !isDiffCurve && (
          <LineChart
            xValues={activeVer.wavenumbers}
            series={[
              { name: 'ERA5 真値', color: '#0f2233', values: leadBlock.truth_spectrum, width: 2.2 },
              ...allComparedRuns
                .filter((c) => c.vr.by_lead[String(spatialLead)])
                .map((c) => ({
                  name: formatSeriesName(c, '', ` (+${spatialLead}h)`),
                  color: c.color,
                  values: c.vr.by_lead[String(spatialLead)].pred_spectrum,
                  dashed: hasCompare && c.id === baseId,
                  width: c.id === targetId ? 2.4 : 1.9,
                })),
            ]}
            xLabel="東西波数 k (中高緯度 28–62° 平均)"
            yLabel="Power"
            logX
            logY
            height={208}
          />
        )}
        {chartTab === 'spec' && leadBlock && isDiffCurve && specBaseBlock && (() => {
          const refLen = Math.min(
            effectiveDiffBase!.ver.wavenumbers.length,
            specBaseBlock.truth_spectrum.length,
            specBaseBlock.pred_spectrum.length
          );
          let minKLen = refLen;
          const seriesOut: Array<{ name: string; color: string; values: number[]; width?: number; dashed?: boolean }> = [];
          for (const run of nonBaseRuns) {
            const rBlock = run.vr.by_lead[String(spatialLead)];
            if (!rBlock) continue;
            const kLen = Math.min(
              run.ver.wavenumbers.length,
              rBlock.pred_spectrum.length,
              specBaseBlock.pred_spectrum.length
            );
            if (kLen <= 0) continue;
            minKLen = Math.min(minKLen, kLen);
            seriesOut.push({
              name: `${runChartLabel(run.meta)} / ${baseLabel} (dB)`,
              color: run.color,
              values: computeSpectrumDiffDb(rBlock.pred_spectrum.slice(0, kLen), specBaseBlock.pred_spectrum.slice(0, kLen)),
              width: run.id === activeMeta?.run_id ? 2.5 : 2,
            });
          }
          const truthVsBase = computeSpectrumDiffDb(
            specBaseBlock.truth_spectrum.slice(0, minKLen),
            specBaseBlock.pred_spectrum.slice(0, minKLen)
          );
          const trimmedSeries = seriesOut.map((s) => ({ ...s, values: s.values.slice(0, minKLen) }));
          return trimmedSeries.length > 0 ? (
            <LineChart
              xValues={effectiveDiffBase!.ver.wavenumbers.slice(0, minKLen)}
              series={[
                { name: `ERA5 真値 / ${baseLabel} (dB)`, color: '#0f2233', values: truthVsBase, dashed: true, width: 1.9 },
                ...trimmedSeries,
              ]}
              xLabel="東西波数 k (中高緯度 28–62° 平均)"
              yLabel="Power Ratio (dB)"
              logX
              thresholdY={{ value: 0, label: '0 dB (基準一致)', color: '#0f2233' }}
              height={208}
            />
          ) : (
            <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', padding: 12 }}>
              +{spatialLead}h の比較可能なスペクトルデータがありません。
            </div>
          );
        })()}
      </div>
    </section>
  );
}
