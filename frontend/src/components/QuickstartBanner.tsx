import { ArrowRight, CheckCircle2, Download, Sparkles, X } from 'lucide-react';
import type { StudioTab } from './TopNav';

interface QuickstartBannerProps {
  activeTab: StudioTab;
  hasDataPack: boolean;
  hasRuns: boolean;
  isFetching: boolean;
  fetchPct: number;
  onGoTab: (tab: StudioTab) => void;
  onQuickFetch: () => void;
  onDismiss: () => void;
}

export function QuickstartBanner({
  activeTab,
  hasDataPack,
  hasRuns,
  isFetching,
  fetchPct,
  onGoTab,
  onQuickFetch,
  onDismiss,
}: QuickstartBannerProps) {
  const step1Done = hasDataPack;
  const step4Done = hasRuns;

  return (
    <div className="quickstart-bar" role="region" aria-label="はじめてガイド">
      <div className="qs-left">
        <span className="qs-badge">
          <Sparkles size={11} />
          はじめてガイド
        </span>
        <div className="qs-steps">
          <button
            type="button"
            className={`qs-step ${step1Done ? 'is-done' : ''} ${activeTab === 'data' ? 'is-active' : ''}`}
            onClick={() => onGoTab('data')}
          >
            {step1Done ? <CheckCircle2 size={12} /> : <span className="qs-num">1</span>}
            <span>ERA5 データ取得</span>
          </button>
          <span className="qs-arrow">→</span>
          <button
            type="button"
            className={`qs-step ${activeTab === 'editor' ? 'is-active' : ''}`}
            onClick={() => onGoTab('editor')}
          >
            <span className="qs-num">2</span>
            <span>モデル確認・改造</span>
          </button>
          <span className="qs-arrow">→</span>
          <button
            type="button"
            className={`qs-step ${activeTab === 'train' ? 'is-active' : ''}`}
            onClick={() => onGoTab('train')}
          >
            <span className="qs-num">3</span>
            <span>実学習を実行</span>
          </button>
          <span className="qs-arrow">→</span>
          <button
            type="button"
            className={`qs-step ${step4Done ? 'is-done' : ''} ${activeTab === 'verify' ? 'is-active' : ''}`}
            onClick={() => onGoTab('verify')}
          >
            {step4Done ? <CheckCircle2 size={12} /> : <span className="qs-num">4</span>}
            <span>結果を検証</span>
          </button>
        </div>
      </div>

      <div className="qs-right">
        {!hasDataPack ? (
          isFetching ? (
            <span className="qs-status mono">入門データを取得中 ({fetchPct}%)…</span>
          ) : activeTab === 'data' ? (
            <button
              id="btn-qs-fetch-now"
              type="button"
              className="btn btn-sm btn-primary"
              onClick={onQuickFetch}
            >
              <Download size={12} />
              入門データ (64×32・Z500) を今すぐ取得
            </button>
          ) : (
            <button
              id="btn-qs-go-data"
              type="button"
              className="btn btn-sm btn-primary"
              onClick={() => onGoTab('data')}
            >
              まず入門データを取得へ
              <ArrowRight size={12} />
            </button>
          )
        ) : activeTab !== 'train' ? (
          <button
            id="btn-qs-go-train"
            type="button"
            className="btn btn-sm btn-primary"
            onClick={() => onGoTab('train')}
          >
            データ準備OK · 学習タブへ進む
            <ArrowRight size={12} />
          </button>
        ) : (
          <span className="qs-status">左の「学習を開始」ボタンで最初の実学習を実行できます</span>
        )}
        <button
          id="btn-qs-dismiss"
          type="button"
          className="btn btn-sm"
          style={{ padding: '3px 9px', gap: 4 }}
          title="はじめてガイドを閉じる（右上「?」からいつでも再表示できます）"
          aria-label="はじめてガイドを閉じる"
          onClick={onDismiss}
        >
          <span>閉じる</span>
          <X size={13} />
        </button>
      </div>
    </div>
  );
}
