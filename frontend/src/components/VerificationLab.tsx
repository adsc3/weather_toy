import { useEffect, useMemo, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import {
  deleteVerifyRunRemote,
  getVerifyRunRemote,
  patchVerifyRunRemote,
  rerunVerifyRemote,
} from '../api/client';
import { resolveRegionalReport } from '../engine/verificationDiff';
import type {
  ModelIR,
  RegionKey,
  SavedRunMeta,
  VerificationReport,
} from '../types/modelIr';
import { CaseStudyPerturbationPanel } from './verify/CaseStudyPerturbationPanel';
import { RunComparisonDiffTable } from './verify/RunComparisonDiffTable';
import { RunExperimentInspector } from './verify/RunExperimentInspector';
import { RunListSidebar } from './verify/RunListSidebar';
import { SpatialErrorMapsPanel } from './verify/SpatialErrorMapsPanel';
import { VerificationChartsPanel } from './verify/VerificationChartsPanel';
import { VerificationScoreboard } from './verify/VerificationScoreboard';
import { COMPARE_COLORS, type ComparedRunEntry } from './verify/verifyUtils';

interface VerificationLabProps {
  runs: SavedRunMeta[];
  initialRunId?: string | null;
  onRefreshRuns: () => void;
  onGoTrain: () => void;
  onLoadModelToEditor: (ir: ModelIR) => void;
  onRestoreExperimentToTrain: (meta: SavedRunMeta) => void;
  onSaveRunModelAsPreset: (ir: ModelIR) => Promise<boolean>;
}

export function VerificationLab({
  runs,
  initialRunId,
  onRefreshRuns,
  onGoTrain,
  onLoadModelToEditor,
  onRestoreExperimentToTrain,
  onSaveRunModelAsPreset,
}: VerificationLabProps) {
  const [selectedRunId, setSelectedRunId] = useState<string | null>(
    initialRunId ?? runs[0]?.run_id ?? null
  );
  const [prevInitialRunId, setPrevInitialRunId] = useState<string | null | undefined>(initialRunId);
  if (initialRunId !== prevInitialRunId) {
    setPrevInitialRunId(initialRunId);
    if (initialRunId) setSelectedRunId(initialRunId);
  }

  const effectiveSelectedRunId =
    selectedRunId && runs.some((r) => r.run_id === selectedRunId)
      ? selectedRunId
      : runs[0]?.run_id ?? null;

  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [reports, setReports] = useState<
    Record<string, { meta: SavedRunMeta; verification: VerificationReport }>
  >({});
  const [failedRunIds, setFailedRunIds] = useState<Record<string, boolean>>({});
  const [actionToast, setActionToast] = useState<string | null>(null);

  // Verification view controls
  const [targetVar, setTargetVar] = useState<string>('Z500');
  const [activeRegion, setActiveRegion] = useState<RegionKey>('global');
  const [spatialLead, setSpatialLead] = useState<number>(72);
  const [diffBaseId, setDiffBaseId] = useState<string | null>(null);
  const [rerunning, setRerunning] = useState(false);
  const [inspectorExpanded, setInspectorExpanded] = useState(false);

  const showToast = (msg: string) => {
    setActionToast(msg);
    window.setTimeout(() => setActionToast((cur) => (cur === msg ? null : cur)), 2800);
  };

  const pendingRunIds = useMemo(() => {
    const needed = [effectiveSelectedRunId, ...compareIds].filter((x): x is string => Boolean(x));
    return needed.filter((id) => !reports[id] && !failedRunIds[id]);
  }, [effectiveSelectedRunId, compareIds, reports, failedRunIds]);

  const loadingRun = pendingRunIds.length > 0;

  // Load selected & comparison runs
  useEffect(() => {
    if (pendingRunIds.length === 0) return;

    let alive = true;
    Promise.all(pendingRunIds.map((id) => getVerifyRunRemote(id).then((res) => ({ id, res }))))
      .then((loaded) => {
        if (!alive) return;
        const nextReports: Record<string, { meta: SavedRunMeta; verification: VerificationReport }> = {};
        const nextFailed: Record<string, boolean> = {};
        let hasNewReport = false;
        let hasNewFailure = false;
        for (const item of loaded) {
          if (item.res) {
            nextReports[item.id] = item.res;
            hasNewReport = true;
          } else {
            nextFailed[item.id] = true;
            hasNewFailure = true;
          }
        }
        if (hasNewReport) {
          setReports((prev) => ({ ...prev, ...nextReports }));
        }
        if (hasNewFailure) {
          setFailedRunIds((prev) => ({ ...prev, ...nextFailed }));
        }
      });
    return () => {
      alive = false;
    };
  }, [pendingRunIds]);

  const activeEntry = effectiveSelectedRunId ? reports[effectiveSelectedRunId] : undefined;
  const activeVer = activeEntry?.verification;
  const activeMeta = activeEntry?.meta;

  const effectiveTargetVar =
    activeVer && !activeVer.variables.includes(targetVar)
      ? activeVer.primary_variable
      : targetVar;
  const effectiveSpatialLead =
    activeVer && !activeVer.headline_hours.includes(spatialLead)
      ? (activeVer.headline_hours.includes(72)
          ? 72
          : activeVer.headline_hours[activeVer.headline_hours.length - 1])
      : spatialLead;

  const handleRefreshRuns = () => {
    setFailedRunIds({});
    onRefreshRuns();
  };

  const handleDeleteRunById = async (runId: string): Promise<boolean> => {
    const ok = await deleteVerifyRunRemote(runId);
    if (ok) {
      setCompareIds((prev) => prev.filter((x) => x !== runId));
      setReports((prev) => {
        const copy = { ...prev };
        delete copy[runId];
        return copy;
      });
      setFailedRunIds((prev) => {
        if (!prev[runId]) return prev;
        const copy = { ...prev };
        delete copy[runId];
        return copy;
      });
      if (effectiveSelectedRunId === runId) setSelectedRunId(null);
      showToast(`Run '${runId}' を削除しました`);
      onRefreshRuns();
    }
    return ok;
  };

  const handleMoveRunFolder = async (runId: string, nextFolder: string): Promise<boolean> => {
    const trimmed = nextFolder.trim();
    const updated = await patchVerifyRunRemote(runId, { folder: trimmed });
    if (updated) {
      setReports((prev) =>
        prev[runId] ? { ...prev, [runId]: { ...prev[runId], meta: updated } } : prev
      );
      showToast(`Run '${runId}' を '${trimmed || '未分類'}' へ移動しました`);
      onRefreshRuns();
      return true;
    }
    return false;
  };

  const handleRenameRun = async (runId: string, nextName: string): Promise<boolean> => {
    const trimmed = nextName.trim();
    const updated = await patchVerifyRunRemote(runId, { run_name: trimmed });
    if (updated) {
      setReports((prev) =>
        prev[runId] ? { ...prev, [runId]: { ...prev[runId], meta: updated } } : prev
      );
      showToast(trimmed ? `実験名を '${trimmed}' に変更しました` : '実験名をクリアしました');
      onRefreshRuns();
      return true;
    }
    return false;
  };

  const handleSaveRunNote = async (runId: string, note: string): Promise<boolean> => {
    const updated = await patchVerifyRunRemote(runId, note);
    if (updated) {
      setReports((prev) =>
        prev[runId]
          ? {
              ...prev,
              [runId]: {
                meta: updated,
                verification: prev[runId].verification,
              },
            }
          : prev
      );
      onRefreshRuns();
      showToast('Run メモを更新しました');
      return true;
    }
    return false;
  };

  const handleRerunVerification = async (nInits: number) => {
    if (!effectiveSelectedRunId) return;
    setRerunning(true);
    const res = await rerunVerifyRemote(effectiveSelectedRunId, nInits, 120);
    if (res && activeMeta) {
      setReports((prev) => ({
        ...prev,
        [effectiveSelectedRunId]: { meta: activeMeta, verification: res.verification },
      }));
      onRefreshRuns();
    }
    setRerunning(false);
  };

  const handleSaveModelPreset = async (ir: ModelIR) => {
    const ok = await onSaveRunModelAsPreset(ir);
    showToast(ok ? `マイモデル '${ir.name}' に保存しました` : '保存に失敗しました');
  };

  const toggleCompare = (id: string) => {
    if (id === effectiveSelectedRunId) return;
    setCompareIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev.slice(-2), id]
    );
  };

  if (runs.length === 0) {
    return (
      <div className="verify-empty">
        <div className="surface-panel" style={{ maxWidth: 520, width: '100%' }}>
          <div className="panel-header">
            <h2>Forecast Verification パネル</h2>
          </div>
          <div className="surface-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <p style={{ margin: 0, color: 'var(--ink-secondary)', lineHeight: 1.55 }}>
              まだ学習・保存された Run がありません。
              <br />
              <strong>1. Data Studio</strong> でデータパックを取得し、
              <strong>3. Train &amp; Forecast</strong> で学習を実行すると、テスト期間に対する詳細な WeatherBench 検証結果（RMSE・ACC・Skill Horizon・Bias・Activity Ratio・空間誤差マップ・地域別スコア・事例ロールアウト）がここに蓄積されます。
            </p>
            <div style={{ display: 'flex', gap: 8 }}>
              <button type="button" className="btn btn-primary" onClick={onGoTrain}>
                Train &amp; Forecast へ移動
              </button>
              <button type="button" className="btn" onClick={handleRefreshRuns}>
                <RefreshCw size={13} />
                Run 一覧を再読込
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  const varReport = activeVer?.per_variable[effectiveTargetVar];
  const leadBlock = varReport?.by_lead[String(effectiveSpatialLead)];

  const compareEntries: ComparedRunEntry[] = compareIds
    .filter((id) => id !== effectiveSelectedRunId && reports[id]?.verification?.per_variable[effectiveTargetVar])
    .map((id, idx) => ({
      id,
      meta: reports[id].meta,
      ver: reports[id].verification,
      vr: reports[id].verification.per_variable[effectiveTargetVar],
      color: COMPARE_COLORS[idx % COMPARE_COLORS.length],
    }));

  const allComparedRuns: ComparedRunEntry[] =
    activeMeta && activeVer && varReport
      ? [
          {
            id: activeMeta.run_id,
            meta: activeMeta,
            ver: activeVer,
            vr: varReport,
            color: '#1565a8',
          },
          ...compareEntries,
        ]
      : [];

  const hasCompare = compareEntries.length > 0 && allComparedRuns.length >= 2;
  const effectiveDiffBase = hasCompare
    ? allComparedRuns.find((r) => r.id === diffBaseId) ?? compareEntries[0]
    : null;
  const effectiveDiffTarget =
    hasCompare && effectiveDiffBase
      ? effectiveDiffBase.id === activeMeta?.run_id
        ? compareEntries[0]
        : allComparedRuns[0]
      : null;

  const activeRegional =
    activeVer && varReport
      ? resolveRegionalReport(activeVer, varReport, activeRegion)
      : null;
  const baseRegional = effectiveDiffBase
    ? resolveRegionalReport(effectiveDiffBase.ver, effectiveDiffBase.vr, activeRegion)
    : null;

  const comparedMetas: SavedRunMeta[] = activeMeta
    ? [
        activeMeta,
        ...compareIds
          .filter((id) => id !== activeMeta.run_id)
          .map((id) => reports[id]?.meta ?? runs.find((r) => r.run_id === id))
          .filter((x): x is SavedRunMeta => Boolean(x)),
      ]
    : [];

  return (
    <div className="verify-layout">
      <RunListSidebar
        runs={runs}
        selectedRunId={effectiveSelectedRunId}
        compareIds={compareIds}
        activeMeta={activeMeta}
        activeVer={activeVer}
        targetVar={effectiveTargetVar}
        spatialLead={effectiveSpatialLead}
        rerunning={rerunning}
        onSelectRun={setSelectedRunId}
        onToggleCompare={toggleCompare}
        onRefreshRuns={handleRefreshRuns}
        onDeleteRun={handleDeleteRunById}
        onMoveRunFolder={handleMoveRunFolder}
        onRenameRun={handleRenameRun}
        onChangeTargetVar={setTargetVar}
        onChangeSpatialLead={setSpatialLead}
        onRerunVerification={handleRerunVerification}
        onLoadModelToEditor={onLoadModelToEditor}
        onRestoreExperimentToTrain={onRestoreExperimentToTrain}
        onSaveRunModelAsPreset={handleSaveModelPreset}
      />

      <main className="verify-main">
        {actionToast && (
          <div className="diag-card ok" style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
            <strong>{actionToast}</strong>
          </div>
        )}
        {loadingRun && !varReport ? (
          <div className="surface-panel">
            <div className="surface-body">検証レポートを読み込み中...</div>
          </div>
        ) : varReport && activeVer ? (
          <>
            {activeMeta && (
              <RunExperimentInspector
                key={activeMeta.run_id}
                activeMeta={activeMeta}
                expanded={inspectorExpanded}
                onToggleExpanded={() => setInspectorExpanded((v) => !v)}
                onRenameRun={handleRenameRun}
                onSaveRunNote={handleSaveRunNote}
                onLoadModelToEditor={onLoadModelToEditor}
                onRestoreExperimentToTrain={onRestoreExperimentToTrain}
              />
            )}

            {comparedMetas.length >= 2 && (
              <RunComparisonDiffTable comparedMetas={comparedMetas} />
            )}

            <VerificationScoreboard
              activeVer={activeVer}
              activeMeta={activeMeta}
              varReport={varReport}
              targetVar={effectiveTargetVar}
              activeRegion={activeRegion}
              spatialLead={effectiveSpatialLead}
              hasCompare={hasCompare}
              allComparedRuns={allComparedRuns}
              effectiveDiffBase={effectiveDiffBase}
              activeRegional={activeRegional}
              baseRegional={baseRegional}
              onChangeTargetVar={setTargetVar}
              onChangeActiveRegion={setActiveRegion}
              onChangeSpatialLead={setSpatialLead}
              onChangeDiffBaseId={setDiffBaseId}
            />

            {activeRegional && (
              <VerificationChartsPanel
                activeVer={activeVer}
                activeMeta={activeMeta}
                varReport={varReport}
                leadBlock={leadBlock}
                targetVar={effectiveTargetVar}
                activeRegion={activeRegion}
                spatialLead={effectiveSpatialLead}
                hasCompare={hasCompare}
                compareEntries={compareEntries}
                allComparedRuns={allComparedRuns}
                effectiveDiffBase={effectiveDiffBase}
                activeRegional={activeRegional}
                baseRegional={baseRegional}
              />
            )}

            {leadBlock && (
              <SpatialErrorMapsPanel
                activeVer={activeVer}
                varReport={varReport}
                leadBlock={leadBlock}
                targetVar={effectiveTargetVar}
                activeRegion={activeRegion}
                spatialLead={effectiveSpatialLead}
                hasCompare={hasCompare}
                effectiveDiffBase={effectiveDiffBase}
                effectiveDiffTarget={effectiveDiffTarget}
                onSelectRegion={setActiveRegion}
              />
            )}

            <CaseStudyPerturbationPanel
              key={`${effectiveSelectedRunId ?? ''}:${activeVer.pack_id}`}
              selectedRunId={effectiveSelectedRunId}
              activeVer={activeVer}
              activeMeta={activeMeta}
              varReport={varReport}
              targetVar={effectiveTargetVar}
            />
          </>
        ) : null}
      </main>
    </div>
  );
}
