import { useMemo, useState } from 'react';
import { computeSpatialDiffField } from '../../engine/verificationDiff';
import type {
  RegionKey,
  VerificationLeadBlock,
  VerificationReport,
  VerificationVarReport,
} from '../../types/modelIr';
import { TermTip } from '../HelpTip';
import { WeatherMapCanvas } from '../WeatherMapCanvas';
import {
  fmtSigned,
  fmtVal,
  runChartLabel,
  type ComparedRunEntry,
} from './verifyUtils';

interface SpatialErrorMapsPanelProps {
  activeVer: VerificationReport;
  varReport: VerificationVarReport;
  leadBlock: VerificationLeadBlock;
  targetVar: string;
  activeRegion: RegionKey;
  spatialLead: number;
  hasCompare: boolean;
  effectiveDiffBase: ComparedRunEntry | null;
  effectiveDiffTarget: ComparedRunEntry | null;
  onSelectRegion: (region: RegionKey) => void;
}

export function SpatialErrorMapsPanel({
  activeVer,
  varReport,
  leadBlock,
  targetVar,
  activeRegion,
  spatialLead,
  hasCompare,
  effectiveDiffBase,
  effectiveDiffTarget,
  onSelectRegion,
}: SpatialErrorMapsPanelProps) {
  const [spatialMode, setSpatialMode] = useState<'single' | 'diff'>('single');
  const [spatialBiasDiffKind, setSpatialBiasDiffKind] = useState<'signed' | 'abs_err'>('signed');

  const spatialRmseField = useMemo(
    () => new Float32Array(leadBlock.spatial_rmse),
    [leadBlock]
  );
  const spatialBiasField = useMemo(
    () => new Float32Array(leadBlock.spatial_bias),
    [leadBlock]
  );

  const effSpatialMode: 'single' | 'diff' =
    hasCompare && effectiveDiffBase && effectiveDiffTarget ? spatialMode : 'single';
  const targetBlock = effectiveDiffTarget?.vr.by_lead[String(spatialLead)];
  const baseBlock = effectiveDiffBase?.vr.by_lead[String(spatialLead)];
  const rmseDiff =
    effSpatialMode === 'diff' && targetBlock && baseBlock
      ? computeSpatialDiffField(targetBlock.spatial_rmse, baseBlock.spatial_rmse, 'signed')
      : null;
  const biasDiff =
    effSpatialMode === 'diff' && targetBlock && baseBlock
      ? computeSpatialDiffField(targetBlock.spatial_bias, baseBlock.spatial_bias, spatialBiasDiffKind)
      : null;
  const resolutionMismatch =
    effSpatialMode === 'diff' && targetBlock && baseBlock && (!rmseDiff || !biasDiff);

  const baseLeadBlock = effectiveDiffBase?.vr.by_lead[String(spatialLead)];
  const targetLeadBlock = effectiveDiffTarget?.vr.by_lead[String(spatialLead)];

  return (
    <>
      <section className="surface-panel" id="verify-spatial-panel">
        <div className="panel-header">
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <h2>
              {effSpatialMode === 'diff' && effectiveDiffTarget && effectiveDiffBase
                ? `空間誤差差分マップ (+${spatialLead}h): ${runChartLabel(effectiveDiffTarget.meta)} − ${runChartLabel(effectiveDiffBase.meta)}`
                : `空間誤差分布マップ (+${spatialLead}h)`}
            </h2>
            <span className="mono" style={{ fontSize: 10.5, color: 'var(--ink-muted)' }}>
              {effSpatialMode === 'diff'
                ? '青 = Target が改善（低め） / 赤 = 悪化（高め）'
                : `${activeVer.n_inits} テスト事例平均 · ストームトラック / 境界ノイズ診断`}
            </span>
          </div>
          {hasCompare && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
              {effSpatialMode === 'diff' && (
                <div className="seg-group">
                  <button
                    id="vspatial-bias-signed"
                    type="button"
                    className={`seg-btn ${spatialBiasDiffKind === 'signed' ? 'active' : ''}`}
                    style={{ padding: '2px 6px', fontSize: 10 }}
                    onClick={() => setSpatialBiasDiffKind('signed')}
                  >
                    平均予測差 (A−B)
                  </button>
                  <button
                    id="vspatial-bias-abserr"
                    type="button"
                    className={`seg-btn ${spatialBiasDiffKind === 'abs_err' ? 'active' : ''}`}
                    style={{ padding: '2px 6px', fontSize: 10 }}
                    onClick={() => setSpatialBiasDiffKind('abs_err')}
                  >
                    |Bias| 誤差差
                  </button>
                </div>
              )}
              <div className="seg-group" id="verify-spatial-mode-seg">
                <button
                  id="vspatial-single"
                  type="button"
                  className={`seg-btn ${effSpatialMode === 'single' ? 'active' : ''}`}
                  style={{ padding: '2px 7px', fontSize: 10.5 }}
                  onClick={() => setSpatialMode('single')}
                >
                  単独表示
                </button>
                <button
                  id="vspatial-diff"
                  type="button"
                  className={`seg-btn ${effSpatialMode === 'diff' ? 'active' : ''}`}
                  style={{ padding: '2px 7px', fontSize: 10.5 }}
                  onClick={() => setSpatialMode('diff')}
                >
                  実験間差分 (Δ)
                </button>
              </div>
            </div>
          )}
        </div>
        <div className="surface-body">
          {effSpatialMode === 'diff' ? (
            resolutionMismatch ? (
              <div className="diag-card warn">
                <strong>解像度が異なるため空間マップ差分を描画できません</strong>
                <p>
                  Target ({effectiveDiffTarget?.ver.resolution ?? `${effectiveDiffTarget?.ver.grid_shape?.join('×')}`}) と Base ({effectiveDiffBase?.ver.resolution ?? `${effectiveDiffBase?.ver.grid_shape?.join('×')}`}) の格子数が一致していません。同じ解像度の Run 同士を選択してください。
                </p>
              </div>
            ) : rmseDiff && biasDiff && effectiveDiffTarget ? (
              <div className="maps-grid-2">
                <WeatherMapCanvas
                  field={rmseDiff.diffField}
                  latSize={effectiveDiffTarget.ver.grid_shape?.[0]}
                  lonSize={effectiveDiffTarget.ver.grid_shape?.[1]}
                  title={`空間 RMSE 差分: Target − Base (+${spatialLead}h)`}
                  subtitle={`青: Target 改善 / 赤: 悪化 · 平均 Δ=${fmtSigned(rmseDiff.meanDiff)} ${varReport.unit}`}
                  unit={varReport.unit}
                  palette="diverging"
                  vmin={-rmseDiff.absMax}
                  vmax={rmseDiff.absMax}
                />
                <WeatherMapCanvas
                  field={biasDiff.diffField}
                  latSize={effectiveDiffTarget.ver.grid_shape?.[0]}
                  lonSize={effectiveDiffTarget.ver.grid_shape?.[1]}
                  title={
                    spatialBiasDiffKind === 'abs_err'
                      ? `|Bias| 誤差差: |Target| − |Base| (+${spatialLead}h)`
                      : `平均予測差: Bias Target − Base (+${spatialLead}h)`
                  }
                  subtitle={
                    spatialBiasDiffKind === 'abs_err'
                      ? `青: バイアス縮小 / 赤: 拡大 · 平均 Δ=${fmtSigned(biasDiff.meanDiff)} ${varReport.unit}`
                      : `青: Target 低め / 赤: 高め · 平均 Δ=${fmtSigned(biasDiff.meanDiff)} ${varReport.unit}`
                  }
                  unit={varReport.unit}
                  palette="diverging"
                  vmin={-biasDiff.absMax}
                  vmax={biasDiff.absMax}
                />
              </div>
            ) : (
              <div style={{ fontSize: 11.5, color: 'var(--ink-muted)' }}>
                +{spatialLead}h の空間誤差データが比較対象の片方に存在しません。
              </div>
            )
          ) : (
            <div className="maps-grid-2">
              <WeatherMapCanvas
                field={spatialRmseField}
                latSize={activeVer.grid_shape?.[0]}
                lonSize={activeVer.grid_shape?.[1]}
                title={`空間 RMSE (+${spatialLead}h)`}
                subtitle={`最大 ${leadBlock.spatial_rmse_max} ${varReport.unit}`}
                unit={varReport.unit}
                palette="wind"
                vmin={0}
                vmax={Math.max(1e-4, leadBlock.spatial_rmse_max)}
              />
              <WeatherMapCanvas
                field={spatialBiasField}
                latSize={activeVer.grid_shape?.[0]}
                lonSize={activeVer.grid_shape?.[1]}
                title={`空間 Mean Bias (+${spatialLead}h)`}
                subtitle="青: 過小 / 赤: 過大"
                unit={varReport.unit}
                palette="diverging"
                vmin={-Math.max(1e-4, leadBlock.spatial_bias_absmax)}
                vmax={Math.max(1e-4, leadBlock.spatial_bias_absmax)}
              />
            </div>
          )}
        </div>
      </section>

      <section className="surface-panel">
        <div className="panel-header">
          <h2>地域別スキル比較 (+{spatialLead}h · {targetVar})</h2>
          <span className="mono" style={{ fontSize: 10.5, color: 'var(--ink-muted)' }}>
            単位: {varReport.unit} · 行クリックで上部の領域を切替
            {hasCompare && effectiveDiffTarget && effectiveDiffBase && (
              <> · Δ={runChartLabel(effectiveDiffTarget.meta)}−{runChartLabel(effectiveDiffBase.meta)}</>
            )}
          </span>
        </div>
        <div className="surface-body" style={{ padding: 0, overflowX: 'auto' }}>
          <table className="verify-table">
            <thead>
              <tr>
                <th>地域</th>
                <th>
                  <TermTip title="モデル RMSE" tip="AI モデルの面積重み付き RMSE（小さいほど良い）。持続予報を下回ると緑表示。">
                    モデル RMSE
                  </TermTip>
                </th>
                <th>
                  <TermTip title="持続予報 (Persistence)" tip="初期時刻 (t=0) の場をそのまま変化しないと仮定した基準予報。">
                    持続予報 RMSE
                  </TermTip>
                </th>
                <th>
                  <TermTip title="気候値予報 (Climatology)" tip="1990–2019 の同日・同時刻の平年値をそのまま予測とした基準予報。">
                    気候値 RMSE
                  </TermTip>
                </th>
                <th>
                  <TermTip title="ACC（アノマリー相関係数）" tip="気候値からの偏差パターンの空間相関（1.0 が完全一致、0.6 以上が実用目安）。">
                    ACC
                  </TermTip>
                </th>
                <th>
                  <TermTip title="MAE（平均絶対誤差）" tip="面積重み付き絶対誤差の平均。極端な外れ値の影響を RMSE より受けにくい指標。">
                    MAE
                  </TermTip>
                </th>
                <th>
                  <TermTip title="Mean Bias（系統誤差）" tip="予測値 − 真値 の面積重み付き平均。0 に近いほど系統的な過大(+)/過小(-)バイアスが少ない。" align="right">
                    Mean Bias
                  </TermTip>
                </th>
              </tr>
            </thead>
            <tbody>
              {leadBlock.regions.map((row) => {
                const isSelected = activeRegion === row.region;
                const bRow = baseLeadBlock?.regions.find((r) => r.region === row.region);
                const tRow = targetLeadBlock?.regions.find((r) => r.region === row.region);
                const dRmse = bRow && tRow ? tRow.rmse - bRow.rmse : null;
                const dAcc = bRow && tRow ? tRow.acc - bRow.acc : null;
                return (
                  <tr
                    key={row.region}
                    className={`region-row-btn ${isSelected ? 'region-active' : ''}`}
                    onClick={() => onSelectRegion(row.region as RegionKey)}
                  >
                    <td>
                      {row.label}
                      {isSelected && <span className="diff-tag" style={{ color: 'var(--cobalt)', background: 'var(--cobalt-soft)' }}>表示中</span>}
                    </td>
                    <td className="mono" style={{ fontWeight: 700, color: row.rmse < row.persistence_rmse ? 'var(--ok)' : 'var(--ink-primary)' }}>
                      {fmtVal(row.rmse)}
                      {dRmse !== null && (
                        <span className={`kpi-delta ${dRmse < -1e-9 ? 'good' : dRmse > 1e-9 ? 'bad' : ''}`} title="Target − Base RMSE (負=改善)">
                          {fmtSigned(dRmse)}
                        </span>
                      )}
                    </td>
                    <td className="mono">{fmtVal(row.persistence_rmse)}</td>
                    <td className="mono">{fmtVal(row.climatology_rmse)}</td>
                    <td className="mono">
                      {row.acc.toFixed(3)}
                      {dAcc !== null && (
                        <span className={`kpi-delta ${dAcc > 1e-9 ? 'good' : dAcc < -1e-9 ? 'bad' : ''}`} title="Target − Base ACC (正=改善)">
                          {`${dAcc > 0 ? '+' : ''}${dAcc.toFixed(3)}`}
                        </span>
                      )}
                    </td>
                    <td className="mono">{fmtVal(row.mae)}</td>
                    <td className="mono">{fmtSigned(row.bias)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
