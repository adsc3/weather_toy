import { ArrowLeftRight, Clock, Globe, Layers } from 'lucide-react';
import type { ResolvedRegionalReport } from '../../engine/verificationDiff';
import {
  REGION_OPTIONS,
  getWeatherVarMeta,
  type RegionKey,
  type SavedRunMeta,
  type VerificationReport,
  type VerificationVarReport,
} from '../../types/modelIr';
import { TermTip } from '../HelpTip';
import {
  fmtSigned,
  fmtVal,
  runChartLabel,
  type ComparedRunEntry,
} from './verifyUtils';

interface VerificationScoreboardProps {
  activeVer: VerificationReport;
  activeMeta?: SavedRunMeta;
  varReport: VerificationVarReport;
  targetVar: string;
  activeRegion: RegionKey;
  spatialLead: number;
  hasCompare: boolean;
  allComparedRuns: ComparedRunEntry[];
  effectiveDiffTarget: ComparedRunEntry | null;
  effectiveDiffBase: ComparedRunEntry | null;
  activeRegional: ResolvedRegionalReport | null;
  baseRegional: ResolvedRegionalReport | null;
  onChangeTargetVar: (variable: string) => void;
  onChangeActiveRegion: (region: RegionKey) => void;
  onChangeSpatialLead: (lead: number) => void;
  onChangeDiffTargetId: (runId: string) => void;
  onChangeDiffBaseId: (runId: string) => void;
  onSwapTargetAndBase: () => void;
}

export function VerificationScoreboard({
  activeVer,
  activeMeta,
  varReport,
  targetVar,
  activeRegion,
  spatialLead,
  hasCompare,
  allComparedRuns,
  effectiveDiffTarget,
  effectiveDiffBase,
  activeRegional,
  baseRegional,
  onChangeTargetVar,
  onChangeActiveRegion,
  onChangeSpatialLead,
  onChangeDiffTargetId,
  onChangeDiffBaseId,
  onSwapTargetAndBase,
}: VerificationScoreboardProps) {
  const activeRegionMeta = REGION_OPTIONS.find((r) => r.key === activeRegion) ?? REGION_OPTIONS[0];
  const activeVarMeta = getWeatherVarMeta(targetVar);

  const lhList = activeRegional?.leadHours ?? activeVer.lead_hours;
  const idx24 = lhList.indexOf(24);
  const idx72 = lhList.indexOf(72);
  const idx120 = lhList.indexOf(120);
  const r24 = idx24 >= 0 && activeRegional ? activeRegional.model_rmse[idx24] : null;
  const r72 = idx72 >= 0 && activeRegional ? activeRegional.model_rmse[idx72] : null;
  const p72 = idx72 >= 0 && activeRegional ? activeRegional.persistence_rmse[idx72] : null;
  const r120 = idx120 >= 0 && activeRegional ? activeRegional.model_rmse[idx120] : null;
  const acc72 = idx72 >= 0 && activeRegional ? activeRegional.model_acc[idx72] : null;
  const bias72 = idx72 >= 0 && activeRegional ? activeRegional.model_bias[idx72] : null;
  const act72 =
    idx72 >= 0 && activeRegional?.activity_ratio ? activeRegional.activity_ratio[idx72] : null;
  const margin72 = r72 !== null && p72 ? Math.round(((p72 - r72) / p72) * 100) : null;

  // Deltas displayed inside KPI cards compare Target (active run) against Reference (effectiveDiffBase)
  const activeIsBase = Boolean(effectiveDiffBase && activeMeta && effectiveDiffBase.id === activeMeta.run_id);
  const kpiBase = !activeIsBase && baseRegional ? baseRegional : null;
  const baseIdx24 = kpiBase ? kpiBase.leadHours.indexOf(24) : -1;
  const baseIdx72 = kpiBase ? kpiBase.leadHours.indexOf(72) : -1;
  const baseIdx120 = kpiBase ? kpiBase.leadHours.indexOf(120) : -1;
  const dR24 = r24 !== null && baseIdx24 >= 0 && kpiBase ? r24 - kpiBase.model_rmse[baseIdx24] : null;
  const dR72 = r72 !== null && baseIdx72 >= 0 && kpiBase ? r72 - kpiBase.model_rmse[baseIdx72] : null;
  const dR120 = r120 !== null && baseIdx120 >= 0 && kpiBase ? r120 - kpiBase.model_rmse[baseIdx120] : null;
  const dAcc72 = acc72 !== null && baseIdx72 >= 0 && kpiBase ? acc72 - kpiBase.model_acc[baseIdx72] : null;
  const dHorizon =
    activeRegional?.acc_06_hours !== null &&
    activeRegional?.acc_06_hours !== undefined &&
    kpiBase?.acc_06_hours !== null &&
    kpiBase?.acc_06_hours !== undefined
      ? activeRegional.acc_06_hours - kpiBase.acc_06_hours
      : null;
  const dAct72 =
    act72 !== null && baseIdx72 >= 0 && kpiBase?.activity_ratio
      ? act72 - kpiBase.activity_ratio[baseIdx72]
      : null;

  const useVarDropdown = activeVer.variables.length > 8;

  return (
    <>
      {/* Unified Top Control Strip: Row 1 = Variable Selector, Row 2 = Region, Lead Time, Row 3 (when comparing) = Target vs Reference */}
      <div className="verify-control-strip" id="verify-control-strip">
        <div className="verify-ctrl-row verify-ctrl-row-primary">
          <div className="verify-ctrl-group" style={{ flex: 1 }}>
            <span className="verify-ctrl-label primary">
              <Layers size={14} />
              検証要素
            </span>
            {activeVer.variables.length === 1 ? (
              <span className="verify-pill-btn var active mono" style={{ cursor: 'default' }}>
                {targetVar}
              </span>
            ) : useVarDropdown ? (
              <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <select
                  id="verify-main-var-select"
                  className="select mono verify-var-select-lg"
                  value={targetVar}
                  title="検証対象の気象要素を選択"
                  onChange={(e) => onChangeTargetVar(e.target.value)}
                >
                  {activeVer.variables.map((v) => {
                    const meta = getWeatherVarMeta(v);
                    return (
                      <option key={v} value={v}>
                        {v} — {meta.name} ({meta.unit})
                      </option>
                    );
                  })}
                </select>
                <span className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                  全 {activeVer.variables.length} 要素
                </span>
              </div>
            ) : (
              <div className="verify-pill-group" role="tablist" aria-label="検証要素">
                {activeVer.variables.map((v) => {
                  const meta = getWeatherVarMeta(v);
                  return (
                    <button
                      key={v}
                      type="button"
                      role="tab"
                      aria-selected={targetVar === v}
                      className={`verify-pill-btn var mono ${targetVar === v ? 'active' : ''}`}
                      title={`${meta.name} (${meta.unit})`}
                      onClick={() => onChangeTargetVar(v)}
                    >
                      {v}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
          {!useVarDropdown && (
            <div className="verify-active-var-caption">
              <strong>{activeVarMeta.name}</strong>
              <span className="mono">({varReport.unit})</span>
            </div>
          )}
        </div>

        <div className="verify-ctrl-row verify-ctrl-row-secondary">
          <div className="verify-ctrl-group">
            <span className="verify-ctrl-label">
              <Globe size={13} />
              評価領域
            </span>
            <div className="verify-pill-group" id="verify-region-seg">
              {REGION_OPTIONS.map((reg) => (
                <button
                  key={reg.key}
                  id={`verify-region-${reg.key}`}
                  type="button"
                  className={`verify-pill-btn region ${activeRegion === reg.key ? 'active' : ''}`}
                  title={reg.label}
                  onClick={() => onChangeActiveRegion(reg.key)}
                >
                  {reg.shortLabel}
                </button>
              ))}
            </div>
          </div>

          <div className="verify-ctrl-group">
            <span className="verify-ctrl-label">
              <Clock size={13} />
              リード
            </span>
            <div className="verify-pill-group">
              {activeVer.headline_hours.map((h) => (
                <button
                  key={h}
                  type="button"
                  className={`verify-pill-btn lead mono ${spatialLead === h ? 'active' : ''}`}
                  onClick={() => onChangeSpatialLead(h)}
                >
                  +{h}h
                </button>
              ))}
            </div>
          </div>
        </div>

        {hasCompare && effectiveDiffTarget && effectiveDiffBase && (
          <div className="verify-ctrl-row verify-ctrl-row-secondary" id="verify-diff-pair-row">
            <div className="verify-ctrl-group" style={{ flexWrap: 'wrap', gap: 8 }}>
              <span className="verify-ctrl-label">差分比較 (対象 − 基準)</span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                <span className="run-role-badge target">対象</span>
                <select
                  id="verify-diff-target-select"
                  className="select mono"
                  style={{ width: 'auto', maxWidth: 210, fontSize: 12, padding: '4px 8px' }}
                  value={effectiveDiffTarget.id}
                  title="KPI・詳細・差分の対象実験 (Target) を選択"
                  onChange={(e) => onChangeDiffTargetId(e.target.value)}
                >
                  {allComparedRuns.map((r) => (
                    <option key={r.id} value={r.id}>
                      {runChartLabel(r.meta)}
                    </option>
                  ))}
                </select>
              </span>
              <button
                id="btn-swap-diff-base"
                type="button"
                className="btn btn-sm"
                style={{ padding: '4px 8px' }}
                title="対象 (Target) と基準 (Reference) を入れ替え"
                onClick={onSwapTargetAndBase}
              >
                <ArrowLeftRight size={12} />
              </button>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                <span className="run-role-badge base">基準</span>
                <select
                  id="verify-diff-base-select"
                  className="select mono"
                  style={{ width: 'auto', maxWidth: 210, fontSize: 12, padding: '4px 8px' }}
                  value={effectiveDiffBase.id}
                  title="差分計算 (対象 − 基準) の基準実験 (Reference) を選択"
                  onChange={(e) => onChangeDiffBaseId(e.target.value)}
                >
                  {allComparedRuns.map((r) => (
                    <option key={r.id} value={r.id}>
                      {runChartLabel(r.meta)}
                    </option>
                  ))}
                </select>
              </span>
              <span className="mono" style={{ fontSize: 10.5, color: 'var(--ink-muted)' }}>
                選択中 {allComparedRuns.length} 実験をグラフ比較中
              </span>
            </div>
          </div>
        )}
      </div>

      {activeRegion !== 'global' && activeRegional?.isPartialFallback && (
        <div style={{ fontSize: 10.5, color: 'var(--ink-muted)', padding: '0 2px' }}>
          ※ 旧検証データのため、{activeRegionMeta.label} のスコアは {activeRegional.leadHours.map((h) => `+${h}h`).join(' / ')} のみ表示しています（左下の「詳細 → 再検証」で全リードタイム算出）。
        </div>
      )}

      {/* Headline WeatherBench Scoreboard */}
      <div className="kpi-row" style={{ gridTemplateColumns: 'repeat(6, minmax(0, 1fr))' }}>
        <div className="kpi-item">
          <div className="kpi-label">
            <TermTip
              title={`24h 面積重み付き RMSE（${activeRegionMeta.shortLabel}）`}
              tip="1 日先予報の緯度面積重み cos(lat) 付き二乗平均平方根誤差（小さいほど高精度）。"
            >
              24h RMSE{activeRegion !== 'global' ? ` · ${activeRegionMeta.shortLabel}` : ''}
            </TermTip>
          </div>
          <div className="kpi-val">
            {r24 !== null ? fmtVal(r24) : '—'}
            {dR24 !== null && (
              <span className={`kpi-delta ${dR24 < -1e-9 ? 'good' : dR24 > 1e-9 ? 'bad' : ''}`} title="基準 Run との差 (負=改善)">
                {fmtSigned(dR24)}
              </span>
            )}
          </div>
          <div className="kpi-sub">
            {varReport.unit} (1日先){activeIsBase ? ' · 差分基準' : ''}
          </div>
        </div>
        <div className="kpi-item">
          <div className="kpi-label">
            <TermTip
              title={`72h 面積重み付き RMSE（${activeRegionMeta.shortLabel}）`}
              tip="3 日先予報の面積重み付き RMSE。下の「持続比 -○%」は初期値をそのまま据え置いた持続予報（Persistence）よりどれだけ誤差を削減できたかを示します。"
            >
              72h RMSE{activeRegion !== 'global' ? ` · ${activeRegionMeta.shortLabel}` : ''}
            </TermTip>
          </div>
          <div className="kpi-val">
            {r72 !== null ? fmtVal(r72) : '—'}
            {dR72 !== null && (
              <span className={`kpi-delta ${dR72 < -1e-9 ? 'good' : dR72 > 1e-9 ? 'bad' : ''}`} title="基準 Run との差 (負=改善)">
                {fmtSigned(dR72)}
              </span>
            )}
          </div>
          <div className="kpi-sub">
            {margin72 !== null
              ? margin72 >= 0
                ? `持続比 -${margin72}%`
                : `持続比 +${Math.abs(margin72)}%`
              : varReport.unit}
          </div>
        </div>
        <div className="kpi-item">
          <div className="kpi-label">
            <TermTip
              title={`120h 面積重み付き RMSE（${activeRegionMeta.shortLabel}）`}
              tip="5 日先予報の面積重み付き RMSE。自己回帰ロールアウトの誤差蓄積や長期安定性の指標になります。"
            >
              120h RMSE{activeRegion !== 'global' ? ` · ${activeRegionMeta.shortLabel}` : ''}
            </TermTip>
          </div>
          <div className="kpi-val">
            {r120 !== null ? fmtVal(r120) : '—'}
            {dR120 !== null && (
              <span className={`kpi-delta ${dR120 < -1e-9 ? 'good' : dR120 > 1e-9 ? 'bad' : ''}`} title="基準 Run との差 (負=改善)">
                {fmtSigned(dR120)}
              </span>
            )}
          </div>
          <div className="kpi-sub">{varReport.unit} (5日先)</div>
        </div>
        <div className="kpi-item">
          <div className="kpi-label">
            <TermTip
              title={`72h ACC（${activeRegionMeta.shortLabel}）`}
              tip="気候値（1990–2019 基準）からの偏差（アノマリー）同士の空間相関。1.0 に近いほど気圧の谷・尾根のパターン位置が正確で、0.6 以上が実用的な総観予報の目安です。"
            >
              72h ACC{activeRegion !== 'global' ? ` · ${activeRegionMeta.shortLabel}` : ''}
            </TermTip>
          </div>
          <div className="kpi-val">
            {acc72 !== null ? acc72.toFixed(3) : '—'}
            {dAcc72 !== null && (
              <span className={`kpi-delta ${dAcc72 > 1e-9 ? 'good' : dAcc72 < -1e-9 ? 'bad' : ''}`} title="基準 Run との差 (正=改善)">
                {`${dAcc72 > 0 ? '+' : ''}${dAcc72.toFixed(3)}`}
              </span>
            )}
          </div>
          <div className="kpi-sub">1990–2019 気候値基準</div>
        </div>
        <div className="kpi-item">
          <div className="kpi-label">
            <TermTip
              title={`Skill Horizon（${activeRegionMeta.shortLabel}）`}
              tip="ACC が実用予報の目安である 0.6 を下回るまでのリードタイム（長いほど優秀）。下段は持続予報より RMSE が良い最長時間を示します。"
            >
              Skill Horizon (ACC=0.6)
            </TermTip>
          </div>
          <div className="kpi-val">
            {activeRegional?.acc_06_hours !== null && activeRegional?.acc_06_hours !== undefined
              ? `${activeRegional.acc_06_hours}h`
              : '—'}
            {dHorizon !== null && (
              <span className={`kpi-delta ${dHorizon > 1e-6 ? 'good' : dHorizon < -1e-6 ? 'bad' : ''}`} title="基準 Run との差 (正=改善)">
                {`${dHorizon > 0 ? '+' : ''}${Number(dHorizon.toFixed(1))}h`}
              </span>
            )}
          </div>
          <div className="kpi-sub">
            持続超え:{' '}
            {activeRegional?.beats_persistence_until_hours !== null &&
            activeRegional?.beats_persistence_until_hours !== undefined
              ? `${activeRegional.beats_persistence_until_hours}h まで`
              : '—'}
          </div>
        </div>
        <div className="kpi-item">
          <div className="kpi-label">
            <TermTip
              title={`Activity Ratio / Mean Bias（${activeRegionMeta.shortLabel}）`}
              tip="Activity Ratio = 予測偏差の空間標準偏差 ÷ 真値偏差の空間標準偏差。1.0 が理想で、0.8 を大きく下回ると MSE 平滑化による「ぼやけ」が強い状態です。Bias は平均的な過大(+)・過小(-)の系統誤差。"
              align="right"
            >
              72h Activity / Bias
            </TermTip>
          </div>
          <div className="kpi-val">
            {act72 !== null ? act72.toFixed(2) : '—'}
            {dAct72 !== null && (
              <span className="kpi-delta" title="基準 Run との差">
                {`${dAct72 > 0 ? '+' : ''}${dAct72.toFixed(2)}`}
              </span>
            )}
          </div>
          <div className="kpi-sub">
            Bias: {bias72 !== null ? `${fmtSigned(bias72)} ${varReport.unit}` : '—'}
          </div>
        </div>
      </div>
    </>
  );
}
