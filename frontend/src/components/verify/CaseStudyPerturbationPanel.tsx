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

interface CaseStudyPerturbationPanelProps {
  selectedRunId: string | null;
  activeVer: VerificationReport;
  activeMeta?: SavedRunMeta;
  varReport: VerificationVarReport;
  targetVar: string;
}

export function CaseStudyPerturbationPanel({
  selectedRunId,
  activeVer,
  activeMeta,
  varReport,
  targetVar,
}: CaseStudyPerturbationPanelProps) {
  const defaultCaseIdx =
    (activeVer.cases.find((c) => c.tag === 'worst') ?? activeVer.cases[0])?.init_idx ?? null;

  const [selectedCaseIdx, setSelectedCaseIdx] = useState<number | null>(defaultCaseIdx);
  const [caseResult, setCaseResult] = useState<CaseRolloutResult | null>(null);
  const [fetchedKey, setFetchedKey] = useState<string | null>(null);
  const [manualLoading, setManualLoading] = useState(false);
  const [caseStep, setCaseStep] = useState<number>(0);
  const [casePlaying, setCasePlaying] = useState(false);
  const [paintMode, setPaintMode] = useState(false);
  const [brushSign, setBrushSign] = useState<1 | -1>(1);
  const [perturbations, setPerturbations] = useState<Perturbation[]>([]);

  const effectiveCaseIdx =
    selectedCaseIdx !== null && activeVer.cases.some((c) => c.init_idx === selectedCaseIdx)
      ? selectedCaseIdx
      : defaultCaseIdx;

  const fetchKey =
    selectedRunId && effectiveCaseIdx !== null
      ? `${selectedRunId}:${activeVer.pack_id}:${effectiveCaseIdx}:${targetVar}`
      : null;
  const caseLoading = manualLoading || (fetchKey !== null && fetchedKey !== fetchKey);

  // Fetch real case rollout whenever run, case index, or variable changes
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

  return (
    <section className="surface-panel">
      <div className="playback-bar">
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <strong style={{ fontSize: 12 }}>事例ロールアウト &amp; 初期値摂動実験</strong>
          <HelpTip title="事例ロールアウト & 初期値摂動実験" align="left">
            テスト期間の初期時刻を選び、保存済みモデルで 0h→120h の自己回帰ロールアウトを再生できます。「初期値に摂動を追加」を ON にして中央の地図をクリックすると +0h に局所ガウス摂動を加え、摂動あり/なしの差（Perturbed − Control）からモデルの力学応答・波束伝播を確認できます。
          </HelpTip>
        </span>
        <select
          id="verify-case-select"
          className="select mono"
          style={{ width: 260 }}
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
          +{caseResult?.lead_hours[caseStep] ?? 0}h
        </span>
        <input
          type="range"
          className="range-input"
          style={{ flex: 1, minWidth: 100 }}
          min={0}
          max={Math.max(0, (caseResult?.lead_hours.length ?? 1) - 1)}
          step={1}
          value={caseStep}
          onChange={(e) => setCaseStep(Number(e.target.value))}
        />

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
      </div>

      <div className="surface-body" style={{ padding: 10 }}>
        {caseLoading && (
          <div style={{ marginBottom: 6, fontSize: 11, color: 'var(--cobalt)', fontWeight: 600 }}>
            学習済みモデルでロールアウト推論を実行中...
          </div>
        )}
        {caseTruthField && caseCtrlField && caseThirdField && (
          <div className="maps-grid">
            <WeatherMapCanvas
              field={caseTruthField}
              latSize={caseResult?.lat_size ?? activeVer.grid_shape?.[0]}
              lonSize={caseResult?.lon_size ?? activeVer.grid_shape?.[1]}
              title={`真値 (+${caseResult?.lead_hours[caseStep]}h)`}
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
              title={casePertField ? `摂動予測 (+${caseResult?.lead_hours[caseStep]}h)` : `モデル予測 (+${caseResult?.lead_hours[caseStep]}h)`}
              badge={paintMode ? 'クリックで摂動追加' : undefined}
              subtitle={paintMode ? undefined : activeMeta?.model_name}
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
              title={casePertField ? `摂動応答 (Perturbed − Control) (+${caseResult?.lead_hours[caseStep]}h)` : `誤差 (Pred − Truth) (+${caseResult?.lead_hours[caseStep]}h)`}
              subtitle={casePertField ? '学習済み重みの応答' : '青: 負誤差 / 赤: 正誤差'}
              unit={varReport.unit}
              palette="diverging"
              vmin={-diffSpan}
              vmax={diffSpan}
              markers={casePertField ? perturbations : undefined}
            />
          </div>
        )}
      </div>
    </section>
  );
}
