import { useMemo, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronRight,
  Folder,
  FolderOpen,
  Pencil,
  RefreshCw,
  RotateCcw,
  Save,
  Search,
  Sliders,
  Trash2,
  X,
} from 'lucide-react';
import {
  summarizeLossConfig,
  type ModelIR,
  type SavedRunMeta,
  type VerificationReport,
} from '../../types/modelIr';
import { TermTip } from '../HelpTip';
import { runDisplayName } from './verifyUtils';

interface RunListSidebarProps {
  runs: SavedRunMeta[];
  selectedRunIds: string[];
  targetRunId: string | null;
  baseRunId: string | null;
  runColorMap: Record<string, string>;
  activeMeta?: SavedRunMeta;
  activeVer?: VerificationReport;
  targetVar: string;
  spatialLead: number;
  rerunning: boolean;
  onToggleRun: (runId: string) => void;
  onKeepOnlyTarget: () => void;
  onRefreshRuns: () => void;
  onDeleteRun: (runId: string) => Promise<boolean>;
  onMoveRunFolder: (runId: string, nextFolder: string) => Promise<boolean>;
  onRenameRun: (runId: string, nextName: string) => Promise<boolean>;
  onChangeTargetVar: (variable: string) => void;
  onChangeSpatialLead: (lead: number) => void;
  onRerunVerification: (nInits: number) => Promise<void>;
  onLoadModelToEditor: (ir: ModelIR) => void;
  onRestoreExperimentToTrain: (meta: SavedRunMeta) => void;
  onSaveRunModelAsPreset: (ir: ModelIR) => Promise<void>;
}

export function RunListSidebar({
  runs,
  selectedRunIds,
  targetRunId,
  baseRunId,
  runColorMap,
  activeMeta,
  activeVer,
  targetVar,
  spatialLead,
  rerunning,
  onToggleRun,
  onKeepOnlyTarget,
  onRefreshRuns,
  onDeleteRun,
  onMoveRunFolder,
  onRenameRun,
  onChangeTargetVar,
  onChangeSpatialLead,
  onRerunVerification,
  onLoadModelToEditor,
  onRestoreExperimentToTrain,
  onSaveRunModelAsPreset,
}: RunListSidebarProps) {
  const [runSearch, setRunSearch] = useState('');
  const [runSort, setRunSort] = useState<'newest' | 'rmse' | 'acc'>('newest');
  const [collapsedFolders, setCollapsedFolders] = useState<Record<string, boolean>>({});
  const [editingFolderRunId, setEditingFolderRunId] = useState<string | null>(null);
  const [editingFolderVal, setEditingFolderVal] = useState('');
  const [editingNameRunId, setEditingNameRunId] = useState<string | null>(null);
  const [editingNameVal, setEditingNameVal] = useState('');
  const [confirmDeleteRunId, setConfirmDeleteRunId] = useState<string | null>(null);
  const [showVerifyParams, setShowVerifyParams] = useState(false);
  const [rerunInits, setRerunInits] = useState<number>(32);

  const runFolders = useMemo(() => {
    const s = new Set<string>();
    for (const r of runs) {
      const f = (r.folder ?? '').trim();
      if (f) s.add(f);
    }
    return Array.from(s).sort((a, b) => a.localeCompare(b, 'ja'));
  }, [runs]);

  const groupedRuns = useMemo(() => {
    const q = runSearch.trim().toLowerCase();
    const filtered = runs.filter((r) => {
      if (!q) return true;
      const lossLabel =
        r.loss_summary ||
        summarizeLossConfig(r.train_config?.loss_config, r.train_config?.loss_type);
      return (
        (r.run_name ?? '').toLowerCase().includes(q) ||
        r.model_name.toLowerCase().includes(q) ||
        r.run_id.toLowerCase().includes(q) ||
        (r.run_note ?? '').toLowerCase().includes(q) ||
        (r.folder ?? '').toLowerCase().includes(q) ||
        lossLabel.toLowerCase().includes(q)
      );
    });
    const sorted = [...filtered];
    if (runSort === 'rmse') {
      sorted.sort((a, b) => a.headline.rmse_72h - b.headline.rmse_72h);
    } else if (runSort === 'acc') {
      sorted.sort((a, b) => b.headline.acc_72h - a.headline.acc_72h);
    }
    const map = new Map<string, SavedRunMeta[]>();
    for (const r of sorted) {
      const key = (r.folder ?? '').trim() || '';
      const arr = map.get(key) ?? [];
      arr.push(r);
      map.set(key, arr);
    }
    const entries = Array.from(map.entries()).sort(([a], [b]) => {
      if (!a && b) return 1;
      if (a && !b) return -1;
      return a.localeCompare(b, 'ja');
    });
    return { totalFiltered: filtered.length, entries };
  }, [runs, runSearch, runSort]);

  const handleRenameSubmit = async (runId: string) => {
    const ok = await onRenameRun(runId, editingNameVal);
    if (ok) setEditingNameRunId(null);
  };

  const handleMoveFolderSubmit = async (runId: string) => {
    const ok = await onMoveRunFolder(runId, editingFolderVal);
    if (ok) setEditingFolderRunId(null);
  };

  const handleDeleteSubmit = async (runId: string) => {
    const ok = await onDeleteRun(runId);
    if (ok) setConfirmDeleteRunId(null);
  };

  const isMultiCompare = selectedRunIds.length >= 2;

  return (
    <aside className="verify-rail">
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
        <h2 className="section-title">
          実験結果 ({groupedRuns.totalFiltered}/{runs.length})
        </h2>
        <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          <select
            className="select"
            style={{ width: 'auto', fontSize: 10.5, padding: '2px 6px' }}
            value={runSort}
            title="並び順"
            onChange={(e) => setRunSort(e.target.value as 'newest' | 'rmse' | 'acc')}
          >
            <option value="newest">新しい順</option>
            <option value="rmse">72h RMSE 順</option>
            <option value="acc">72h ACC 順</option>
          </select>
          <button type="button" className="btn btn-sm btn-ghost" onClick={onRefreshRuns} title="一覧更新">
            <RefreshCw size={12} />
          </button>
        </div>
      </div>

      <datalist id="run-folder-suggestions">
        {runFolders.map((f) => (
          <option key={f} value={f} />
        ))}
      </datalist>

      <div className="list-search-wrap">
        <Search size={12} className="list-search-icon" />
        <input
          type="text"
          className="input list-search-input"
          placeholder="モデル・メモ・Loss・フォルダ検索..."
          value={runSearch}
          onChange={(e) => setRunSearch(e.target.value)}
        />
        {runSearch && (
          <button
            type="button"
            className="btn-icon-subtle"
            title="検索クリア"
            onClick={() => setRunSearch('')}
          >
            <X size={11} />
          </button>
        )}
      </div>

      <div className="run-selection-bar">
        <span>
          選択中: <strong className="mono">{selectedRunIds.length}</strong> 件
          <span style={{ color: 'var(--ink-muted)', marginLeft: 4 }}>· クリックで複数選択</span>
        </span>
        {isMultiCompare && (
          <button
            id="btn-verify-solo-target"
            type="button"
            className="btn btn-sm btn-ghost"
            style={{ padding: '1px 6px', fontSize: 10 }}
            title="対象 (Target) の1件のみに戻す"
            onClick={onKeepOnlyTarget}
          >
            1件に戻す
          </button>
        )}
      </div>

      <div className="run-list">
        {groupedRuns.totalFiltered === 0 ? (
          <div style={{ fontSize: 11, color: 'var(--ink-muted)', padding: '8px 6px' }}>
            該当する実験結果がありません。
          </div>
        ) : (
          groupedRuns.entries.map(([folderName, items]) => {
            const fKey = folderName || '__uncategorized__';
            const isCollapsed = Boolean(collapsedFolders[fKey]);
            return (
              <div key={fKey} className="folder-group">
                <button
                  type="button"
                  className="folder-header"
                  onClick={() =>
                    setCollapsedFolders((prev) => ({ ...prev, [fKey]: !prev[fKey] }))
                  }
                >
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, minWidth: 0 }}>
                    {isCollapsed ? <ChevronRight size={12} /> : <ChevronDown size={12} />}
                    {isCollapsed ? <Folder size={12} /> : <FolderOpen size={12} />}
                    <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {folderName || '未分類'}
                    </span>
                  </span>
                  <span className="folder-count">{items.length}</span>
                </button>

                {!isCollapsed && (
                  <div className="folder-items">
                    {items.map((r) => {
                      const isSelected = selectedRunIds.includes(r.run_id);
                      const isTarget = r.run_id === targetRunId;
                      const isBase = isMultiCompare && r.run_id === baseRunId;
                      const runColor = runColorMap[r.run_id];
                      const isEditingF = editingFolderRunId === r.run_id;
                      const isEditingN = editingNameRunId === r.run_id;
                      const isConfirmDel = confirmDeleteRunId === r.run_id;
                      const lossLabel =
                        r.loss_summary ||
                        summarizeLossConfig(r.train_config?.loss_config, r.train_config?.loss_type);
                      const dispName = runDisplayName(r);
                      return (
                        <div
                          key={r.run_id}
                          className={`run-item ${isSelected ? 'active' : ''}`}
                          style={
                            isSelected && runColor
                              ? { borderLeftColor: runColor }
                              : undefined
                          }
                          role="checkbox"
                          aria-checked={isSelected}
                          onClick={() => onToggleRun(r.run_id)}
                        >
                          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 5 }}>
                            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, minWidth: 0, flex: 1 }}>
                              <span
                                className="run-item-check"
                                style={
                                  isSelected && runColor
                                    ? { background: runColor, borderColor: runColor }
                                    : undefined
                                }
                                aria-hidden="true"
                              >
                                {isSelected && <Check size={11} strokeWidth={3} />}
                              </span>
                              <strong
                                className="mono"
                                style={{ fontSize: 11.5, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
                                title={`${dispName} (${r.run_id})`}
                              >
                                {dispName}
                              </strong>
                              {isMultiCompare && isTarget && (
                                <span className="run-role-badge target" title="差分・詳細の対象実験 (Target)">
                                  対象
                                </span>
                              )}
                              {isBase && (
                                <span className="run-role-badge base" title="差分の基準実験 (Reference)">
                                  基準
                                </span>
                              )}
                            </div>
                            <div className="run-item-actions" onClick={(e) => e.stopPropagation()}>
                              <button
                                type="button"
                                className="btn-icon-subtle"
                                title="実験名を変更"
                                onClick={() => {
                                  setConfirmDeleteRunId(null);
                                  setEditingFolderRunId(null);
                                  setEditingNameRunId(isEditingN ? null : r.run_id);
                                  setEditingNameVal(r.run_name ?? '');
                                }}
                              >
                                <Pencil size={10.5} />
                              </button>
                              <button
                                type="button"
                                className="btn-icon-subtle"
                                title="フォルダ変更"
                                onClick={() => {
                                  setConfirmDeleteRunId(null);
                                  setEditingNameRunId(null);
                                  setEditingFolderRunId(isEditingF ? null : r.run_id);
                                  setEditingFolderVal(r.folder ?? '');
                                }}
                              >
                                <Folder size={11} />
                              </button>
                              {isConfirmDel ? (
                                <button
                                  type="button"
                                  className="btn btn-sm btn-danger"
                                  style={{ padding: '1px 5px', fontSize: 9.5 }}
                                  onClick={() => handleDeleteSubmit(r.run_id)}
                                >
                                  削除
                                </button>
                              ) : (
                                <button
                                  type="button"
                                  className="btn-icon-del"
                                  title="この Run を削除"
                                  onClick={() => {
                                    setEditingFolderRunId(null);
                                    setEditingNameRunId(null);
                                    setConfirmDeleteRunId(r.run_id);
                                  }}
                                >
                                  <Trash2 size={11} />
                                </button>
                              )}
                            </div>
                          </div>
                          {r.run_note && (
                            <div
                              style={{ fontSize: 10.5, color: 'var(--teal)', fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
                              title={r.run_note}
                            >
                              {r.run_note}
                            </div>
                          )}
                          <div className="mono" style={{ fontSize: 9.5, color: 'var(--ink-secondary)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {r.run_name ? `${r.model_name} · ` : ''}{r.run_id} · H={r.dataset_config?.history_steps ?? 2} · {(r.total_params / 1e3).toFixed(0)}K
                          </div>
                          <div className="mono" style={{ fontSize: 9.3, color: 'var(--ink-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={lossLabel}>
                            Loss: {lossLabel}
                          </div>
                          <div className="mono" style={{ fontSize: 10.5, color: 'var(--cobalt)', fontWeight: 600 }}>
                            72h RMSE {r.headline.rmse_72h} {r.headline.unit} · ACC {r.headline.acc_72h.toFixed(3)}
                          </div>

                          {isEditingN && (
                            <div
                              style={{ display: 'flex', gap: 4, alignItems: 'center', marginTop: 4 }}
                              onClick={(e) => e.stopPropagation()}
                            >
                              <input
                                type="text"
                                className="input"
                                style={{ fontSize: 10.5, padding: '2px 6px', flex: 1 }}
                                placeholder={`実験名（空欄で ${r.model_name}）`}
                                value={editingNameVal}
                                autoFocus
                                onChange={(e) => setEditingNameVal(e.target.value)}
                                onKeyDown={(e) => {
                                  if (e.key === 'Enter') handleRenameSubmit(r.run_id);
                                  else if (e.key === 'Escape') setEditingNameRunId(null);
                                }}
                              />
                              <button
                                type="button"
                                className="btn btn-sm btn-primary"
                                style={{ padding: '2px 6px' }}
                                title="実験名を保存"
                                onClick={() => handleRenameSubmit(r.run_id)}
                              >
                                <Check size={11} />
                              </button>
                            </div>
                          )}

                          {isEditingF && (
                            <div
                              style={{ display: 'flex', gap: 4, alignItems: 'center', marginTop: 4 }}
                              onClick={(e) => e.stopPropagation()}
                            >
                              <input
                                type="text"
                                list="run-folder-suggestions"
                                className="input"
                                style={{ fontSize: 10.5, padding: '2px 6px', flex: 1 }}
                                placeholder="フォルダ名（空欄で未分類）"
                                value={editingFolderVal}
                                autoFocus
                                onChange={(e) => setEditingFolderVal(e.target.value)}
                                onKeyDown={(e) => {
                                  if (e.key === 'Enter') handleMoveFolderSubmit(r.run_id);
                                  else if (e.key === 'Escape') setEditingFolderRunId(null);
                                }}
                              />
                              <button
                                type="button"
                                className="btn btn-sm btn-primary"
                                style={{ padding: '2px 6px' }}
                                title="フォルダを保存"
                                onClick={() => handleMoveFolderSubmit(r.run_id)}
                              >
                                <Check size={11} />
                              </button>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Compact Bottom Verification Controls (collapsible to maximize Run list height) */}
      <div className="verify-rail-footer">
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <select
            id="verify-var-select"
            className="select mono"
            style={{ width: 82, fontSize: 11, padding: '3px 6px' }}
            value={targetVar}
            title="検証対象変数"
            onChange={(e) => onChangeTargetVar(e.target.value)}
          >
            {(activeVer?.variables ?? ['Z500']).map((v) => (
              <option key={v} value={v}>{v}</option>
            ))}
          </select>
          <div className="seg-group" style={{ flex: 1 }}>
            {(activeVer?.headline_hours ?? [24, 72, 120]).map((h) => (
              <button
                key={h}
                type="button"
                className={`seg-btn ${spatialLead === h ? 'active' : ''}`}
                style={{ flex: 1, padding: '3px 4px', fontSize: 10.5 }}
                onClick={() => onChangeSpatialLead(h)}
              >
                +{h}h
              </button>
            ))}
          </div>
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            style={{ padding: '3px 6px' }}
            title="再検証・復元ツールを開閉"
            onClick={() => setShowVerifyParams((v) => !v)}
          >
            {showVerifyParams ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
            詳細
          </button>
        </div>

        {showVerifyParams && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 7, marginTop: 8, paddingTop: 8, borderTop: '1px solid var(--border)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <label className="field-label" style={{ margin: 0, whiteSpace: 'nowrap' }}>
                <TermTip
                  title="評価初期時刻数 (N_inits)"
                  tip="テスト期間から均等抽出する予報開始時刻の数。増やすほど RMSE / ACC の統計精度が上がりますが、再検証の計算時間も比例して増えます。"
                >
                  N_inits
                </TermTip>
              </label>
              <input
                type="number"
                className="input mono"
                style={{ width: 66, padding: '3px 6px', fontSize: 11 }}
                min={8}
                max={120}
                step={8}
                value={rerunInits}
                onChange={(e) => setRerunInits(Number(e.target.value))}
              />
              <button
                id="btn-rerun-verify"
                type="button"
                className="btn btn-sm btn-primary"
                style={{ flex: 1 }}
                disabled={rerunning || !targetRunId}
                onClick={() => onRerunVerification(rerunInits)}
              >
                <RefreshCw size={11} />
                {rerunning ? '再検証中...' : '再検証'}
              </button>
            </div>

            {activeMeta && activeMeta.ir && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                <button
                  id="btn-restore-editor"
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onLoadModelToEditor(activeMeta.ir!)}
                >
                  <Sliders size={11} />
                  このモデルを Model Editor で開く
                </button>
                <button
                  id="btn-restore-train"
                  type="button"
                  className="btn btn-sm btn-teal"
                  onClick={() => onRestoreExperimentToTrain(activeMeta)}
                >
                  <RotateCcw size={11} />
                  全設定を Train タブへ復元
                </button>
                <button
                  id="btn-save-run-model"
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onSaveRunModelAsPreset(activeMeta.ir!)}
                >
                  <Save size={11} />
                  このモデルをマイモデル保存
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
