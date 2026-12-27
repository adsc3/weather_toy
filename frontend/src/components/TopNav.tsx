import { Activity, BarChart3, Database, HelpCircle, Layers, Wind } from 'lucide-react';
import { getResolutionSpec, type HealthInfo, type ResolutionKey } from '../types/modelIr';

export type StudioTab = 'data' | 'editor' | 'train' | 'verify';

interface TopNavProps {
  activeTab: StudioTab;
  onTabChange: (tab: StudioTab) => void;
  modelName: string;
  variables: string[];
  resolution?: ResolutionKey;
  totalParams: number;
  health: HealthInfo;
  savedRunsCount: number;
  fetchBadge?: string | null;
  trainBadge?: string | null;
  quickstartOpen?: boolean;
  onToggleQuickstart?: () => void;
}

function fmtParams(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`;
  return String(n);
}

export function TopNav({
  activeTab,
  onTabChange,
  modelName,
  variables,
  resolution,
  totalParams,
  health,
  savedRunsCount,
  fetchBadge,
  trainBadge,
  quickstartOpen,
  onToggleQuickstart,
}: TopNavProps) {
  const resSpec = getResolutionSpec(resolution);
  return (
    <header className="topbar">
      <div className="brand">
        <div className="brand-mark" aria-hidden="true">
          <Wind size={16} />
        </div>
        <div className="brand-text">
          <h1>AtmosToy Studio</h1>
          <div className="brand-sub">{resSpec.shortLabel} 全球 AI気象モデル・サンドボックス (MIT)</div>
        </div>
      </div>

      <nav className="tab-bar" aria-label="ワークステーション切替">
        <button
          id="tab-data-studio"
          type="button"
          className={`tab-btn ${activeTab === 'data' ? 'active' : ''}`}
          onClick={() => onTabChange('data')}
        >
          <span className="tab-index">1</span>
          <Database size={13} />
          Data Studio
          {fetchBadge && <span className="tab-live-pill">{fetchBadge}</span>}
        </button>
        <button
          id="tab-model-editor"
          type="button"
          className={`tab-btn ${activeTab === 'editor' ? 'active' : ''}`}
          onClick={() => onTabChange('editor')}
        >
          <span className="tab-index">2</span>
          <Layers size={13} />
          Model Editor
        </button>
        <button
          id="tab-train-lab"
          type="button"
          className={`tab-btn ${activeTab === 'train' ? 'active' : ''}`}
          onClick={() => onTabChange('train')}
        >
          <span className="tab-index">3</span>
          <Activity size={13} />
          Train &amp; Forecast
          {trainBadge && <span className="tab-live-pill">{trainBadge}</span>}
        </button>
        <button
          id="tab-verification"
          type="button"
          className={`tab-btn ${activeTab === 'verify' ? 'active' : ''}`}
          onClick={() => onTabChange('verify')}
        >
          <span className="tab-index">4</span>
          <BarChart3 size={13} />
          Verification
          {savedRunsCount > 0 && (
            <span className="tab-count">{savedRunsCount}</span>
          )}
        </button>
      </nav>

      <div className="topbar-meta">
        <span className="meta-tag mono" title="アクティブモデル">
          {modelName} · {fmtParams(totalParams)}
        </span>
        <span className="meta-tag mono" title="予報変数">
          {variables.join(', ')}
        </span>
        <span className="meta-tag" title="バックエンド実行環境">
          <span className={`status-dot ${health.online ? '' : 'offline'}`} />
          {health.online
            ? health.torch_available
              ? `PyTorch (${health.device ?? 'cpu'})`
              : 'API 接続中'
            : 'ローカル計算'}
        </span>
        {onToggleQuickstart && (
          <button
            id="btn-nav-quickstart"
            type="button"
            className={`btn btn-sm ${quickstartOpen ? 'btn-primary' : ''}`}
            style={{ padding: '4px 7px', borderRadius: 999, flexShrink: 0 }}
            title={quickstartOpen ? 'はじめてガイドを閉じる' : 'はじめてガイドを表示'}
            aria-label={quickstartOpen ? 'はじめてガイドを閉じる' : 'はじめてガイドを表示'}
            aria-pressed={Boolean(quickstartOpen)}
            onClick={onToggleQuickstart}
          >
            <HelpCircle size={14} />
          </button>
        )}
      </div>
    </header>
  );
}
