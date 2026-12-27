import { useEffect, useMemo, useState } from 'react';
import { Brush, Eraser, Pause, Play, Sparkles } from 'lucide-react';
import { runVerifyCaseRemote } from '../../api/client';
import { diffFields, type Perturbation } from '../../engine/weatherSim';
import {
  computeFieldBounds,
  getWeatherVarMeta,
  type CaseRolloutResult,
  type SavedRunMeta,
  type VerificationReport,
  type VerificationVarReport,
} from '../../types/modelIr';
import { HelpTip } from '../HelpTip';
import { WeatherMapCanvas } from '../WeatherMapCanvas';
import { fmtSigned, runChartLabel, type ComparedRunEntry } from './verifyUtils';

interface CaseStudyPerturbationPanelProps {
  selectedRunId: string | null;
  activeVer: VerificationReport;
  activeMeta?: SavedRunMeta;
  varReport: VerificationVarReport;
  targetVar: string;
  hasCompare?: boolean;
  diffTarget?: ComparedRunEntry | null;
  diffBase?: ComparedRunEntry | null;
}

export function CaseStudyPerturbationPanel({
  selectedRunId,
  activeVer,
  activeMeta,
  varReport,
  targetVar,
  hasCompare = false,
  diffTarget = null,
  diffBase = null,
}: CaseStudyPerturbationPanelProps) {
  const defaultCaseIdx =
    (activeVer.cases.find((c) => c.tag === 'worst') ?? activeVer.cases[0])?.init_idx ?? null;

  const [selectedCaseIdx, setSelectedCaseIdx] = useState<number | null>(defaultCaseIdx);
  const [caseResult, setCaseResult] = useState<CaseRolloutResult | null>(null);
  const [baseCaseResult, setBaseCaseResult] = useState<CaseRolloutResult | null>(null);
  const [fetchedKey, setFetchedKey] = useState<string | null>(null);
  const [baseFetchedKey, setBaseFetchedKey] = useState<string | null>(null);
  const [manualLoading, setManualLoading] = useState(false);
  const [caseStep, setCaseStep] = useState<number>(0);
  const [casePlaying, setCasePlaying] = useState(false);
  const [paintMode, setPaintMode] = useState(false);
  const [brushSign, setBrushSign] = useState<1 | -1>(1);
  const [perturbations, setPerturbations] = useState<Perturbation[]>([]);
  const [viewMode, setViewMode] = useState<'single' | 'compare'>('single');
  const [compareDiffKind, setCompareDiffKind] = useState<'pred' | 'err_improve'>('pred');

  const effViewMode: 'single' | 'compare' =
    hasCompare && diffTarget && diffBase ? viewMode : 'single';

  const effectiveCaseIdx =
    selectedCaseIdx !== null && activeVer.cases.some((c) => c.init_idx === selectedCaseIdx)
      ? selectedCaseIdx
      : defaultCaseIdx;

  const selectedCaseMeta = useMemo(
    () => activeVer.cases.find((c) => c.init_idx === effectiveCaseIdx) ?? null,
    [activeVer.cases, effectiveCaseIdx]
  );

  const fetchKey =
    selectedRunId && effectiveCaseIdx !== null
      ? `${selectedRunId}:${activeVer.pack_id}:${effectiveCaseIdx}:${targetVar}`
      : null;

  const baseRunId = effViewMode === 'compare' && diffBase ? diffBase.id : null;
  const baseFetchKey =
    baseRunId && effectiveCaseIdx !== null
      ? `${baseRunId}:${selectedCaseMeta?.init_time ?? effectiveCaseIdx}:${targetVar}`
      : null;

  const caseLoading =
    manualLoading ||
    (fetchKey !== null && fetchedKey !== fetchKey) ||
    (baseFetchKey !== null && baseFetchedKey !== baseFetchKey);

  // Fetch target (active) case rollout whenever run, case index, or variable changes
  useEffect(() => {
    if (!selectedRunId || effectiveCaseIdx === null || !fetchKey) return;
    let alive = true;
    runVerifyCaseRemote(selectedRunId, effectiveCaseIdx, targetVar, 120, [])
      .then((res) => {
        if (!alive) return;
        setCaseResult(res);
        if (res) {
          const idx72 = res.lead_hours.indexOf(72);
          setCaseStep(idx72 >= 0 ? idx72 : Math.floor(res.lead_hours.length / 2));
        }
      })
      .finally(() => {
        if (alive) setFetchedKey(fetchKey);
      });
    return () => {
      alive = false;
    };
  }, [fetchKey, selectedRunId, effectiveCaseIdx, targetVar]);

  // Fetch reference (base) case rollout when in 2x2 inter-experiment comparison mode
  useEffect(() => {
    if (!baseRunId || effectiveCaseIdx === null || !baseFetchKey) return;
    let alive = true;
    runVerifyCaseRemote(
      baseRunId,
      effectiveCaseIdx,
      targetVar,
      120,
      [],
      selectedCaseMeta?.init_time
    )
      .then((res) => {
        if (!alive) return;
        setBaseCaseResult(res);
      })
      .finally(() => {
        if (alive) setBaseFetchedKey(baseFetchKey);
      });
    return () => {
      alive = false;
    };
  }, [baseFetchKey, baseRunId, effectiveCaseIdx, targetVar, selectedCaseMeta?.init_time]);

  // Playback timer for real case rollout
  useEffect(() => {
    if (!casePlaying || !caseResult) return;
    const t = window.setInterval(() => {
      setCaseStep((s) => (s >= caseResult.lead_hours.length - 1 ? 0 : s + 1));
    }, 380);
    return () => window.clearInterval(t);
  }, [casePlaying, caseResult]);

  const handleRunPerturbedCase = async () => {
    if (!selectedRunId || effectiveCaseIdx === null) return;
    setManualLoading(true);
    const res = await runVerifyCaseRemote(selectedRunId, effectiveCaseIdx, targetVar, 120, perturbations);
    if (res) setCaseResult(res);
    setManualLoading(false);
  };

  const varMeta = getWeatherVarMeta(targetVar);
  const currentLeadHour = caseResult?.lead_hours[caseStep] ?? 0;

  const caseTruthField = useMemo(
    () => (caseResult && caseResult.truth[caseStep] ? new Float32Array(caseResult.truth[caseStep]) : null),
    [caseResult, caseStep]
  );
  const caseCtrlField = useMemo(
    () => (caseResult && caseResult.control[caseStep] ? new Float32Array(caseResult.control[caseStep]) : null),
    [caseResult, caseStep]
  );
  const casePertField = useMemo(
    () => (caseResult?.perturbed && caseResult.perturbed[caseStep] ? new Float32Array(caseResult.perturbed[caseStep]) : null),
    [caseResult, caseStep]
  );
  const caseThirdField = useMemo(() => {
    if (casePertField && caseCtrlField) return diffFields(casePertField, caseCtrlField);
    if (caseCtrlField && caseTruthField) return diffFields(caseCtrlField, caseTruthField);
    return null;
  }, [casePertField, caseCtrlField, caseTruthField]);

  // Align Reference rollout step by matching lead hour
  const baseStepIdx = useMemo(() => {
    if (!baseCaseResult) return -1;
    const exact = baseCaseResult.lead_hours.indexOf(currentLeadHour);
    if (exact >= 0) return exact;
    return caseStep < baseCaseResult.control.length ? caseStep : -1;
  }, [baseCaseResult, currentLeadHour, caseStep]);

  const baseCtrlField = useMemo(
    () =>
      baseCaseResult && baseStepIdx >= 0 && baseCaseResult.control[baseStepIdx]
        ? new Float32Array(baseCaseResult.control[baseStepIdx])
        : null,
    [baseCaseResult, baseStepIdx]
  );

  const compareResolutionMismatch = Boolean(
    effViewMode === 'compare' &&
      caseResult &&
      baseCaseResult &&
      (caseResult.lat_size !== baseCaseResult.lat_size ||
        caseResult.lon_size !== baseCaseResult.lon_size)
  );

  const compareDiffStats = useMemo(() => {
    if (
      effViewMode !== 'compare' ||
      compareResolutionMismatch ||
      !caseCtrlField ||
      !baseCtrlField ||
      caseCtrlField.length !== baseCtrlField.length
    ) {
      return null;
    }
    const n = caseCtrlField.length;
    const out = new Float32Array(n);
    let sum = 0;
    let maxAbs = 1e-4;
    if (compareDiffKind === 'err_improve' && caseTruthField && caseTruthField.length === n) {
      for (let i = 0; i < n; i++) {
        const d = Math.abs(caseCtrlField[i] - caseTruthField[i]) - Math.abs(baseCtrlField[i] - caseTruthField[i]);
        out[i] = d;
        sum += d;
        const a = Math.abs(d);
        if (a > maxAbs) maxAbs = a;
      }
    } else {
      for (let i = 0; i < n; i++) {
        const d = caseCtrlField[i] - baseCtrlField[i];
        out[i] = d;
        sum += d;
        const a = Math.abs(d);
        if (a > maxAbs) maxAbs = a;
      }
    }
    return {
      field: out,
      mean: sum / Math.max(1, n),
      maxAbs,
    };
  }, [effViewMode, compareResolutionMismatch, caseCtrlField, baseCtrlField, caseTruthField, compareDiffKind]);

  const casePalette = varMeta.palette ?? 'geopotential';
  const caseBounds = useMemo(() => {
    if (varMeta.autoScale && caseTruthField) {
      return computeFieldBounds(caseTruthField, varMeta.min, varMeta.max, casePalette === 'diverging');
    }
    return {
      vmin: varMeta.min,
      vmax: varMeta.max,
      contourStep: targetVar === 'Z500' ? 60 : targetVar === 'MSLP' ? 8 : undefined,
    };
  }, [varMeta, caseTruthField, casePalette, targetVar]);

  const diffSpan = useMemo(() => {
    if (targetVar === 'Z500') return 180;
    if (targetVar === 'T850') return 9;
    if (targetVar === 'MSLP' || targetVar === 'U500' || targetVar === 'V500') return 16;
    if (caseThirdField) return Math.max(1e-4, computeFieldBounds(caseThirdField, -1, 1, true).vmax);
    return 1;
  }, [targetVar, caseThirdField]);

  const targetLabel = diffTarget ? runChartLabel(diffTarget.meta) : activeMeta?.model_name ?? '対象';
  const baseLabel = diffBase ? runChartLabel(diffBase.meta) : '基準';

  return (
    <section className="surface-panel" id="verify-case-panel">
      <div className="playback-bar">
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <strong style={{ fontSize: 12 }}>事例ロールアウト &amp; 実験間予報比較</strong>
          <HelpTip title="事例ロールアウト & 実験間予報比較" align="left">
            テスト期間の初期時刻を選び、保存済みモデルで 0h→120h の自己回帰ロールアウトを再生できます。複数実験を選択中は「実験間比較 (2×2)」に切り替えて、真値・対象予測・基準予測・実験間差分（予測差 / 誤差改善）を同じ初期時刻で並べて確認できます。単独モードでは初期値摂動（バタフライ実験）も実行できます。
          </HelpTip>
        </span>
        <select
          id="verify-case-select"
          className="select mono"
          style={{ width: 250 }}
          value={effectiveCaseIdx ?? ''}
          onChange={(e) => {
            setSelectedCaseIdx(Number(e.target.value));
            setPerturbations([]);
          }}
        >
          {activeVer.cases.map((c) => (
            <option key={c.init_idx} value={c.init_idx}>
              {c.tag ? `[${c.tag.toUpperCase()}] ` : ''}
              {c.init_time} (RMSE {c.rmse_ref})
            </option>
          ))}
        </select>

        {hasCompare && diffTarget && diffBase && (
          <div className="seg-group" id="verify-case-mode-seg">
            <button
              id="vcase-single"
              type="button"
              className={`seg-btn ${effViewMode === 'single' ? 'active' : ''}`}
              style={{ padding: '2px 7px', fontSize: 10.5 }}
              onClick={() => setViewMode('single')}
            >
              単独（誤差・摂動）
            </button>
            <button
              id="vcase-compare"
              type="button"
              className={`seg-btn ${effViewMode === 'compare' ? 'active' : ''}`}
              style={{ padding: '2px 7px', fontSize: 10.5 }}
              onClick={() => {
                setViewMode('compare');
                setPaintMode(false);
              }}
            >
              実験間比較 (2×2)
            </button>
          </div>
        )}

        {effViewMode === 'compare' && (
          <div className="seg-group" id="verify-case-diff-kind-seg">
            <button
              id="vcase-diff-pred"
              type="button"
              className={`seg-btn ${compareDiffKind === 'pred' ? 'active' : ''}`}
              style={{ padding: '2px 7px', fontSize: 10 }}
              onClick={() => setCompareDiffKind('pred')}
            >
              予測差 (対象−基準)
            </button>
            <button
              id="vcase-diff-improve"
              type="button"
              className={`seg-btn ${compareDiffKind === 'err_improve' ? 'active' : ''}`}
              style={{ padding: '2px 7px', fontSize: 10 }}
              onClick={() => setCompareDiffKind('err_improve')}
            >
              誤差改善 (|Err_T|−|Err_R|)
            </button>
          </div>
        )}

        <button
          type="button"
          className="btn btn-sm btn-primary"
          disabled={!caseResult}
          onClick={() => setCasePlaying((p) => !p)}
        >
          {casePlaying ? <Pause size={12} /> : <Play size={12} />}
          {casePlaying ? '停止' : '再生'}
        </button>
        <span className="mono" style={{ fontSize: 11.5, fontWeight: 700, minWidth: 52 }}>
          +{currentLeadHour}h
        </span>
        <input
          type="range"
          className="range-input"
          style={{ flex: 1, minWidth: 90 }}
          min={0}
          max={Math.max(0, (caseResult?.lead_hours.length ?? 1) - 1)}
          step={1}
          value={caseStep}
          onChange={(e) => setCaseStep(Number(e.target.value))}
        />

        {effViewMode === 'single' && (
          <>
            <button
              type="button"
              className={`btn btn-sm ${paintMode ? 'btn-teal' : ''}`}
              onClick={() => {
                setPaintMode((p) => !p);
                if (!paintMode) setCaseStep(0);
              }}
            >
              <Brush size={12} />
              初期値に摂動を追加
            </button>
            {paintMode && (
              <>
                <div className="seg-group" style={{ width: 116 }}>
                  <button type="button" className={`seg-btn ${brushSign === 1 ? 'active' : ''}`} onClick={() => setBrushSign(1)}>+高</button>
                  <button type="button" className={`seg-btn ${brushSign === -1 ? 'active' : ''}`} onClick={() => setBrushSign(-1)}>−低</button>
                </div>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  disabled={perturbations.length === 0 || caseLoading}
                  onClick={handleRunPerturbedCase}
                >
                  <Sparkles size={12} />
                  摂動ロールアウト実行 ({perturbations.length}点)
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setPerturbations([]);
                    if (selectedRunId && effectiveCaseIdx !== null) {
                      runVerifyCaseRemote(selectedRunId, effectiveCaseIdx, targetVar, 120, []).then(setCaseResult);
                    }
                  }}
                >
                  <Eraser size={12} />
                </button>
              </>
            )}
          </>
        )}
      </div>

      <div className="surface-body" style={{ padding: 10 }}>
        {caseLoading && (
          <div style={{ marginBottom: 6, fontSize: 11, color: 'var(--cobalt)', fontWeight: 600 }}>
            {effViewMode === 'compare'
              ? '対象・基準の両モデルでロールアウト推論を実行中...'
              : '学習済みモデルでロールアウト推論を実行中...'}
          </div>
        )}

        {effViewMode === 'compare' ? (
          compareResolutionMismatch ? (
            <div className="diag-card warn">
              <strong>解像度が異なるため実験間の事例予報マップを比較できません</strong>
              <p>
                対象 ({caseResult?.resolution ?? `${caseResult?.lat_size}×${caseResult?.lon_size}`}) と基準 ({baseCaseResult?.resolution ?? `${baseCaseResult?.lat_size}×${baseCaseResult?.lon_size}`}) の格子数が一致していません。同じ解像度の実験同士を選択してください。
              </p>
            </div>
          ) : !caseLoading && caseResult && !baseCaseResult ? (
            <div className="diag-card warn">
              <strong>基準実験 ({baseLabel}) で同じ初期時刻 ({caseResult.init_time}) の事例を取得できませんでした</strong>
              <p>
                データ期間または予報変数が一致しない可能性があります。同じテスト期間・共通変数を持つ実験同士を選択してください。
              </p>
            </div>
          ) : caseTruthField && caseCtrlField && baseCtrlField && compareDiffStats ? (
            <div className="maps-grid-2" id="verify-case-compare-grid">
              <WeatherMapCanvas
                field={caseTruthField}
                latSize={caseResult?.lat_size ?? activeVer.grid_shape?.[0]}
                lonSize={caseResult?.lon_size ?? activeVer.grid_shape?.[1]}
                title={`1. ERA5 真値 (+${currentLeadHour}h)`}
                subtitle={caseResult?.init_time}
                unit={varReport.unit}
                palette={casePalette}
                vmin={caseBounds.vmin}
                vmax={caseBounds.vmax}
                contourStep={caseBounds.contourStep}
              />
              <WeatherMapCanvas
                field={caseCtrlField}
                latSize={caseResult?.lat_size ?? activeVer.grid_shape?.[0]}
                lonSize={caseResult?.lon_size ?? activeVer.grid_shape?.[1]}
                title={`2. 対象: ${targetLabel} (+${currentLeadHour}h)`}
                badge="対象"
                unit={varReport.unit}
                palette={casePalette}
                vmin={caseBounds.vmin}
                vmax={caseBounds.vmax}
                contourStep={caseBounds.contourStep}
              />
              <WeatherMapCanvas
                field={baseCtrlField}
                latSize={baseCaseResult?.lat_size ?? activeVer.grid_shape?.[0]}
                lonSize={baseCaseResult?.lon_size ?? activeVer.grid_shape?.[1]}
                title={`3. 基準: ${baseLabel} (+${currentLeadHour}h)`}
                badge="基準"
                unit={varReport.unit}
                palette={casePalette}
                vmin={caseBounds.vmin}
                vmax={caseBounds.vmax}
                contourStep={caseBounds.contourStep}
              />
              <WeatherMapCanvas
                field={compareDiffStats.field}
                latSize={caseResult?.lat_size ?? activeVer.grid_shape?.[0]}
                lonSize={caseResult?.lon_size ?? activeVer.grid_shape?.[1]}
                title={
                  compareDiffKind === 'err_improve'
                    ? `4. 誤差改善: |Err_対象| − |Err_基準| (+${currentLeadHour}h)`
                    : `4. 予測差分: 対象 − 基準 (+${currentLeadHour}h)`
                }
                subtitle={
                  compareDiffKind === 'err_improve'
                    ? `青: 対象が改善 / 赤: 基準が優位 · 平均 Δ=${fmtSigned(compareDiffStats.mean)} ${varReport.unit}`
                    : `青: 対象低め / 赤: 対象高め · 最大 |Δ|=${compareDiffStats.maxAbs.toFixed(1)} ${varReport.unit}`
                }
                unit={varReport.unit}
                palette="diverging"
                vmin={-compareDiffStats.maxAbs}
                vmax={compareDiffStats.maxAbs}
              />
            </div>
          ) : null
        ) : (
          caseTruthField && caseCtrlField && caseThirdField && (
            <div className="maps-grid">
              <WeatherMapCanvas
                field={caseTruthField}
                latSize={caseResult?.lat_size ?? activeVer.grid_shape?.[0]}
                lonSize={caseResult?.lon_size ?? activeVer.grid_shape?.[1]}
                title={`真値 (+${currentLeadHour}h)`}
                subtitle={caseResult?.init_time}
                unit={varReport.unit}
                palette={casePalette}
                vmin={caseBounds.vmin}
                vmax={caseBounds.vmax}
                contourStep={caseBounds.contourStep}
              />
              <WeatherMapCanvas
                field={casePertField ?? caseCtrlField}
                latSize={caseResult?.lat_size ?? activeVer.grid_shape?.[0]}
                lonSize={caseResult?.lon_size ?? activeVer.grid_shape?.[1]}
                title={casePertField ? `摂動予測 (+${currentLeadHour}h)` : `モデル予測 (+${currentLeadHour}h)`}
                badge={paintMode ? 'クリックで摂動追加' : undefined}
                subtitle={paintMode ? undefined : targetLabel}
                unit={varReport.unit}
                palette={casePalette}
                vmin={caseBounds.vmin}
                vmax={caseBounds.vmax}
                contourStep={caseBounds.contourStep}
                interactivePaint={paintMode}
                markers={perturbations}
                onPaint={(latDeg, lonDeg) => {
                  setPerturbations((prev) => [...prev, { latDeg, lonDeg, ampMeters: 160 * brushSign }]);
                }}
              />
              <WeatherMapCanvas
                field={caseThirdField}
                latSize={caseResult?.lat_size ?? activeVer.grid_shape?.[0]}
                lonSize={caseResult?.lon_size ?? activeVer.grid_shape?.[1]}
                title={casePertField ? `摂動応答 (Perturbed − Control) (+${currentLeadHour}h)` : `誤差 (Pred − Truth) (+${currentLeadHour}h)`}
                subtitle={casePertField ? '学習済み重みの応答' : '青: 負誤差 / 赤: 正誤差'}
                unit={varReport.unit}
                palette="diverging"
                vmin={-diffSpan}
                vmax={diffSpan}
                markers={casePertField ? perturbations : undefined}
              />
            </div>
          )
        )}
      </div>
    </section>
  );
}
