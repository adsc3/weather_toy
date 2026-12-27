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
  const initialFirst = initialRunId ?? runs[0]?.run_id ?? null;
  const [selectedRunIds, setSelectedRunIds] = useState<string[]>(
    initialFirst ? [initialFirst] : []
  );
  const [diffTargetId, setDiffTargetId] = useState<string | null>(initialFirst);
  const [diffBaseId, setDiffBaseId] = useState<string | null>(null);
  const [prevInitialRunId, setPrevInitialRunId] = useState<string | null | undefined>(initialRunId);
  if (initialRunId !== prevInitialRunId) {
    setPrevInitialRunId(initialRunId);
    if (initialRunId) {
      setSelectedRunIds((prev) =>
        prev.includes(initialRunId) ? prev : [initialRunId, ...prev]
      );
      setDiffTargetId(initialRunId);
    }
  }

  const effectiveSelectedIds = useMemo(() => {
    const valid = selectedRunIds.filter((id) => runs.some((r) => r.run_id === id));
    if (valid.length > 0) return valid;
    return runs[0] ? [runs[0].run_id] : [];
  }, [selectedRunIds, runs]);

  const effectiveTargetId =
    diffTargetId && effectiveSelectedIds.includes(diffTargetId)
      ? diffTargetId
      : effectiveSelectedIds[0] ?? null;

  const effectiveBaseId =
    effectiveSelectedIds.length >= 2
      ? diffBaseId &&
        effectiveSelectedIds.includes(diffBaseId) &&
        diffBaseId !== effectiveTargetId
        ? diffBaseId
        : effectiveSelectedIds.find((id) => id !== effectiveTargetId) ?? null
      : null;

  const runColorMap = useMemo(() => {
    const map: Record<string, string> = {};
    effectiveSelectedIds.forEach((id, idx) => {
      map[id] = COMPARE_COLORS[idx % COMPARE_COLORS.length];
    });
    return map;
  }, [effectiveSelectedIds]);

  const [reports, setReports] = useState<
    Record<string, { meta: SavedRunMeta; verification: VerificationReport }>
  >({});
  const [failedRunIds, setFailedRunIds] = useState<Record<string, boolean>>({});
  const [actionToast, setActionToast] = useState<string | null>(null);

  // Verification view controls
  const [targetVar, setTargetVar] = useState<string>('Z500');
  const [activeRegion, setActiveRegion] = useState<RegionKey>('global');
  const [spatialLead, setSpatialLead] = useState<number>(72);
  const [rerunning, setRerunning] = useState(false);
  const [inspectorExpanded, setInspectorExpanded] = useState(false);

  const showToast = (msg: string) => {
    setActionToast(msg);
    window.setTimeout(() => setActionToast((cur) => (cur === msg ? null : cur)), 2800);
  };

  const pendingRunIds = useMemo(() => {
    return effectiveSelectedIds.filter((id) => !reports[id] && !failedRunIds[id]);
  }, [effectiveSelectedIds, reports, failedRunIds]);

  const loadingRun = pendingRunIds.length > 0;

  // Load all selected runs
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

  const activeEntry = effectiveTargetId ? reports[effectiveTargetId] : undefined;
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

  const handleToggleRun = (runId: string) => {
    setSelectedRunIds((prev) => {
      const current = prev.filter((id) => runs.some((r) => r.run_id === id));
      const baseList = current.length > 0 ? current : effectiveSelectedIds;
      if (baseList.includes(runId)) {
        if (baseList.length <= 1) return baseList;
        return baseList.filter((id) => id !== runId);
      }
      return [...baseList, runId];
    });
  };

  const handleKeepOnlyTarget = () => {
    if (!effectiveTargetId) return;
    setSelectedRunIds([effectiveTargetId]);
    setDiffTargetId(effectiveTargetId);
    setDiffBaseId(null);
  };

  const handleChangeDiffTargetId = (nextId: string) => {
    if (nextId === effectiveBaseId && effectiveTargetId) {
      setDiffBaseId(effectiveTargetId);
    }
    setDiffTargetId(nextId);
  };

  const handleChangeDiffBaseId = (nextId: string) => {
    if (nextId === effectiveTargetId && effectiveBaseId) {
      setDiffTargetId(effectiveBaseId);
    }
    setDiffBaseId(nextId);
  };

  const handleSwapTargetAndBase = () => {
    if (!effectiveTargetId || !effectiveBaseId) return;
    setDiffTargetId(effectiveBaseId);
    setDiffBaseId(effectiveTargetId);
  };

  const handleDeleteRunById = async (runId: string): Promise<boolean> => {
    const ok = await deleteVerifyRunRemote(runId);
    if (ok) {
      setSelectedRunIds((prev) => prev.filter((x) => x !== runId));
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
      if (diffTargetId === runId) setDiffTargetId(null);
      if (diffBaseId === runId) setDiffBaseId(null);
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
    if (!effectiveTargetId) return;
    setRerunning(true);
    const res = await rerunVerifyRemote(effectiveTargetId, nInits, 120);
    if (res && activeMeta) {
      setReports((prev) => ({
        ...prev,
        [effectiveTargetId]: { meta: activeMeta, verification: res.verification },
      }));
      onRefreshRuns();
    }
    setRerunning(false);
  };

  const handleSaveModelPreset = async (ir: ModelIR) => {
    const ok = await onSaveRunModelAsPreset(ir);
    showToast(ok ? `マイモデル '${ir.name}' に保存しました` : '保存に失敗しました');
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

  const allComparedRuns: ComparedRunEntry[] = effectiveSelectedIds
    .filter((id) => Boolean(reports[id]?.verification?.per_variable[effectiveTargetVar]))
    .map((id) => ({
      id,
      meta: reports[id].meta,
      ver: reports[id].verification,
      vr: reports[id].verification.per_variable[effectiveTargetVar],
      color: runColorMap[id] ?? COMPARE_COLORS[0],
    }));

  const effectiveDiffTarget =
    allComparedRuns.find((r) => r.id === effectiveTargetId) ?? allComparedRuns[0] ?? null;
  const effectiveDiffBase =
    allComparedRuns.length >= 2 && effectiveDiffTarget
      ? allComparedRuns.find((r) => r.id === effectiveBaseId && r.id !== effectiveDiffTarget.id) ??
        allComparedRuns.find((r) => r.id !== effectiveDiffTarget.id) ??
        null
      : null;
  const hasCompare = Boolean(effectiveDiffTarget && effectiveDiffBase && allComparedRuns.length >= 2);

  const activeRegional =
    activeVer && varReport
      ? resolveRegionalReport(activeVer, varReport, activeRegion)
      : null;
  const baseRegional = effectiveDiffBase
    ? resolveRegionalReport(effectiveDiffBase.ver, effectiveDiffBase.vr, activeRegion)
    : null;

  const comparedMetas: SavedRunMeta[] = effectiveSelectedIds
    .map((id) => reports[id]?.meta ?? runs.find((r) => r.run_id === id))
    .filter((x): x is SavedRunMeta => Boolean(x));

  return (
    <div className="verify-layout">
      <RunListSidebar
        runs={runs}
        selectedRunIds={effectiveSelectedIds}
        targetRunId={effectiveTargetId}
        baseRunId={effectiveBaseId}
        runColorMap={runColorMap}
        activeMeta={activeMeta}
        activeVer={activeVer}
        targetVar={effectiveTargetVar}
        spatialLead={effectiveSpatialLead}
        rerunning={rerunning}
        onToggleRun={handleToggleRun}
        onKeepOnlyTarget={handleKeepOnlyTarget}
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
              effectiveDiffTarget={effectiveDiffTarget}
              effectiveDiffBase={effectiveDiffBase}
              activeRegional={activeRegional}
              baseRegional={baseRegional}
              onChangeTargetVar={setTargetVar}
              onChangeActiveRegion={setActiveRegion}
              onChangeSpatialLead={setSpatialLead}
              onChangeDiffTargetId={handleChangeDiffTargetId}
              onChangeDiffBaseId={handleChangeDiffBaseId}
              onSwapTargetAndBase={handleSwapTargetAndBase}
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
                allComparedRuns={allComparedRuns}
                effectiveDiffTarget={effectiveDiffTarget}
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
              key={activeVer.pack_id}
              selectedRunId={effectiveTargetId}
              activeVer={activeVer}
              activeMeta={activeMeta}
              varReport={varReport}
              targetVar={effectiveTargetVar}
              hasCompare={hasCompare}
              diffTarget={effectiveDiffTarget}
              diffBase={effectiveDiffBase}
            />
          </>
        ) : null}
      </main>
    </div>
  );
}
