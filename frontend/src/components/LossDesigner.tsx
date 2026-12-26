import { useState } from 'react';
import { ChevronDown, ChevronRight, Code2, FlaskConical, Maximize2, Save, Trash2, X } from 'lucide-react';
import { dryRunLossRemote } from '../api/client';
import {
  DEFAULT_CUSTOM_LOSS_CODE,
  summarizeLossConfig,
  type HealthInfo,
  type LossConfig,
  type LossDryRunResult,
  type LossPresetItem,
} from '../types/modelIr';
import { TermTip } from './HelpTip';

interface LossDesignerProps {
  value: LossConfig;
  variables: string[];
  resolution?: string;
  presets: LossPresetItem[];
  health: HealthInfo;
  onChange: (next: LossConfig) => void;
  onSaveLoss: (name: string, desc: string, cfg: LossConfig) => Promise<boolean>;
  onDeleteLoss: (lossId: string) => Promise<void>;
}

const FALLBACK_PRESETS: LossPresetItem[] = [
  {
    id: 'local_pure_mse',
    name: 'Pure Lat-MSE（デフォルト・標準）',
    description: '純粋な cos(lat) 面積重み付き MSE',
    builtin: true,
    loss_config: {
      mode: 'composite',
      mse_weight: 1.0,
      mae_weight: 0.0,
      huber_weight: 0.0,
      huber_delta: 1.0,
      charbonnier_weight: 0.0,
      charbonnier_eps: 0.001,
      spectral_weight: 0.0,
      spectral_band: 'synoptic',
      gradient_weight: 0.0,
      activity_weight: 0.0,
      use_lat_weight: true,
      variable_weights: {},
      rollout_weight_mode: 'uniform',
      rollout_step_weights: [1.0, 1.0, 1.0, 1.0],
      custom_name: '',
      custom_code: DEFAULT_CUSTOM_LOSS_CODE,
    },
  },
  {
    id: 'local_pure_mae',
    name: 'Pure Lat-MAE（L1・シャープ傾向）',
    description: '純粋な cos(lat) 面積重み付き MAE (L1)',
    builtin: true,
    loss_config: {
      mode: 'composite',
      mse_weight: 0.0,
      mae_weight: 1.0,
      huber_weight: 0.0,
      huber_delta: 1.0,
      charbonnier_weight: 0.0,
      charbonnier_eps: 0.001,
      spectral_weight: 0.0,
      spectral_band: 'synoptic',
      gradient_weight: 0.0,
      activity_weight: 0.0,
      use_lat_weight: true,
      variable_weights: {},
      rollout_weight_mode: 'uniform',
      rollout_step_weights: [1.0, 1.0, 1.0, 1.0],
      custom_name: '',
      custom_code: DEFAULT_CUSTOM_LOSS_CODE,
    },
  },
  {
    id: 'local_mse_spec',
    name: 'MSE + Spectral（ぼやけ抑制）',
    description: '面積重み MSE + 東西 FFT スペクトル一致',
    builtin: true,
    loss_config: {
      mode: 'composite',
      mse_weight: 1.0,
      mae_weight: 0.0,
      huber_weight: 0.0,
      huber_delta: 1.0,
      charbonnier_weight: 0.0,
      charbonnier_eps: 0.001,
      spectral_weight: 0.15,
      spectral_band: 'synoptic',
      gradient_weight: 0.0,
      activity_weight: 0.0,
      use_lat_weight: true,
      variable_weights: {},
      rollout_weight_mode: 'uniform',
      rollout_step_weights: [1.0, 1.0, 1.0, 1.0],
      custom_name: '',
      custom_code: DEFAULT_CUSTOM_LOSS_CODE,
    },
  },
  {
    id: 'local_huber_mix',
    name: 'Huber (δ=0.75) + MSE + Spec',
    description: '極端現象に強い Huber + MSE/Spectral ブレンド',
    builtin: true,
    loss_config: {
      mode: 'composite',
      mse_weight: 0.4,
      mae_weight: 0.0,
      huber_weight: 0.6,
      huber_delta: 0.75,
      charbonnier_weight: 0.0,
      charbonnier_eps: 0.001,
      spectral_weight: 0.15,
      spectral_band: 'synoptic',
      gradient_weight: 0.0,
      activity_weight: 0.0,
      use_lat_weight: true,
      variable_weights: {},
      rollout_weight_mode: 'uniform',
      rollout_step_weights: [1.0, 1.0, 1.0, 1.0],
      custom_name: '',
      custom_code: DEFAULT_CUSTOM_LOSS_CODE,
    },
  },
];

export function LossDesigner({
  value,
  variables,
  resolution,
  presets,
  health,
  onChange,
  onSaveLoss,
  onDeleteLoss,
}: LossDesignerProps) {
  const effectivePresets = presets.length > 0 ? presets : FALLBACK_PRESETS;
  const [expanded, setExpanded] = useState(false);
  const [selectedPresetId, setSelectedPresetId] = useState<string>('');
  const [dryRes, setDryRes] = useState<LossDryRunResult | null>(null);
  const [testing, setTesting] = useState(false);
  const [saveOpen, setSaveOpen] = useState(false);
  const [saveName, setSaveName] = useState('');
  const [saveDesc, setSaveDesc] = useState('');
  const [codeModalOpen, setCodeModalOpen] = useState(false);

  const patch = (partial: Partial<LossConfig>) => {
    setDryRes(null);
    onChange({ ...value, ...partial });
  };

  const runDryTest = async () => {
    setTesting(true);
    const r = await dryRunLossRemote(value, variables, resolution);
    setDryRes(r ?? { ok: false, error: 'バックエンドに接続できませんでした。' });
    setTesting(false);
  };

  const handleSave = async () => {
    if (!saveName.trim()) return;
    const cfgToSave =
      value.mode === 'custom' && !value.custom_name
        ? { ...value, custom_name: saveName.trim() }
        : value;
    const ok = await onSaveLoss(saveName.trim(), saveDesc.trim(), cfgToSave);
    if (ok) {
      if (value.mode === 'custom') onChange(cfgToSave);
      setSaveOpen(false);
      setSaveName('');
      setSaveDesc('');
    }
  };

  const activePreset = effectivePresets.find((p) => p.id === selectedPresetId);

  return (
    <div className="loss-designer">
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
        <span className="field-label">損失関数（Loss）</span>
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          {expanded && (
            <button
              type="button"
              className="btn-link"
              onClick={() => {
                setSaveName(value.mode === 'custom' ? value.custom_name || 'my-custom-loss' : 'my-blend-loss');
                setSaveDesc(summarizeLossConfig(value));
                setSaveOpen((o) => !o);
              }}
            >
              <Save size={10} /> 保存
            </button>
          )}
          <button
            id="btn-loss-details-toggle"
            type="button"
            className="btn-link"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 2 }}
            onClick={() => setExpanded((e) => !e)}
          >
            {expanded ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
            詳細設定
          </button>
        </div>
      </div>

      {/* Preset selector (always visible for quick MSE / MAE / Spectral switching) */}
      <div style={{ display: 'flex', gap: 4 }}>
        <select
          id="loss-preset-select"
          className="select"
          style={{ fontSize: 11, padding: '4px 6px' }}
          value={selectedPresetId}
          onChange={(e) => {
            const id = e.target.value;
            setSelectedPresetId(id);
            const found = effectivePresets.find((p) => p.id === id);
            if (found) {
              setDryRes(null);
              onChange({
                ...found.loss_config,
                // Preserve Rollout step weights managed in the Rollout Curriculum card
                rollout_weight_mode: value.rollout_weight_mode,
                rollout_step_weights: value.rollout_step_weights,
                custom_code: found.loss_config.custom_code || DEFAULT_CUSTOM_LOSS_CODE,
                variable_weights: { ...(found.loss_config.variable_weights ?? {}) },
              });
              if (found.loss_config.mode === 'custom') setExpanded(true);
            }
          }}
        >
          <option value="">現在: {summarizeLossConfig(value)}（切替...）</option>
          <optgroup label="組み込みプリセット">
            {effectivePresets.filter((p) => p.builtin).map((p) => (
              <option key={p.id} value={p.id}>{p.name}</option>
            ))}
          </optgroup>
          {effectivePresets.some((p) => !p.builtin) && (
            <optgroup label="マイ Loss（保存済み）">
              {effectivePresets.filter((p) => !p.builtin).map((p) => (
                <option key={p.id} value={p.id}>★ {p.name}</option>
              ))}
            </optgroup>
          )}
        </select>
        {activePreset && !activePreset.builtin && (
          <button
            type="button"
            className="btn btn-sm btn-danger"
            title="保存済み Loss を削除"
            onClick={async () => {
              await onDeleteLoss(activePreset.id);
              setSelectedPresetId('');
            }}
          >
            <Trash2 size={11} />
          </button>
        )}
      </div>

      {/* Formula summary pill */}
      <div className="loss-formula-pill mono" title={summarizeLossConfig(value)}>
        L = {summarizeLossConfig(value)}
      </div>

      {expanded && (
        <>
          {saveOpen && (
            <div className="loss-save-pop">
              <input
                type="text"
                className="input"
                style={{ fontSize: 11, padding: '4px 6px' }}
                placeholder="Loss 保存名..."
                value={saveName}
                onChange={(e) => setSaveName(e.target.value)}
              />
              <input
                type="text"
                className="input"
                style={{ fontSize: 10.5, padding: '3px 6px' }}
                placeholder="メモ（任意）..."
                value={saveDesc}
                onChange={(e) => setSaveDesc(e.target.value)}
              />
              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 5 }}>
                <button type="button" className="btn btn-sm" onClick={() => setSaveOpen(false)}>閉じる</button>
                <button type="button" className="btn btn-sm btn-primary" onClick={handleSave}>保存する</button>
              </div>
            </div>
          )}

          {/* Mode Switch: Composite GUI vs Custom PyTorch */}
          <div className="seg-group" style={{ width: '100%' }}>
            <button
              id="loss-mode-composite"
              type="button"
              className={`seg-btn ${value.mode === 'composite' ? 'active' : ''}`}
              onClick={() => patch({ mode: 'composite' })}
            >
              合成ビルダー
            </button>
            <button
              id="loss-mode-custom"
              type="button"
              className={`seg-btn ${value.mode === 'custom' ? 'active' : ''}`}
              onClick={() =>
                patch({
                  mode: 'custom',
                  custom_code: value.custom_code?.trim() ? value.custom_code : DEFAULT_CUSTOM_LOSS_CODE,
                })
              }
            >
              <Code2 size={10} style={{ marginRight: 3, verticalAlign: -1 }} />
              カスタム PyTorch
            </button>
          </div>
          {value.mode === 'composite' ? (
            <div className="loss-terms-grid">
              <div className="loss-term-row">
                <label>
                  <TermTip
                    title="MSE (L2 誤差)"
                    tip="予測と真値の二乗誤差の平均。WeatherBench 標準で RMSE 最小化に最も効きますが、長期予報では不確実性を平均化して場がぼやけやすくなります。"
                  >
                    MSE (L2)
                  </TermTip>
                </label>
                <input
                  type="number"
                  className="input mono"
                  min={0}
                  max={10}
                  step={0.1}
                  value={value.mse_weight}
                  onChange={(e) => patch({ mse_weight: Math.max(0, Number(e.target.value)) })}
                />
              </div>
              <div className="loss-term-row">
                <label>
                  <TermTip
                    title="MAE (L1 誤差)"
                    tip="予測と真値の絶対誤差の平均。大きな外れ値に引っ張られにくく、MSE と比べて前線やトラフがシャープに残りやすい性質があります。"
                  >
                    MAE (L1)
                  </TermTip>
                </label>
                <input
                  type="number"
                  className="input mono"
                  min={0}
                  max={10}
                  step={0.1}
                  value={value.mae_weight}
                  onChange={(e) => patch({ mae_weight: Math.max(0, Number(e.target.value)) })}
                />
              </div>
              <div className="loss-term-row">
                <label>
                  <TermTip
                    title="Huber Loss"
                    tip="誤差が小さい領域では MSE（滑らかな収束）、大きい領域では MAE（外れ値に頑健）に切り替わる折衷損失。発達する低気圧やブロッキング等の極端現象に強くなります。"
                  >
                    Huber 重み
                  </TermTip>
                </label>
                <input
                  type="number"
                  className="input mono"
                  min={0}
                  max={10}
                  step={0.1}
                  value={value.huber_weight}
                  onChange={(e) => patch({ huber_weight: Math.max(0, Number(e.target.value)) })}
                />
              </div>
              {value.huber_weight > 0 && (
                <div className="loss-term-row sub">
                  <label>
                    <TermTip
                      title="Huber 閾値 δ"
                      tip="標準化空間で L2 (MSE) と L1 (MAE) を切り替える境界値 δ。小さいほど L1 に近づき外れ値耐性が増し、大きいほど MSE に近づきます（目安: 0.5〜1.5）。"
                    >
                      └ Huber δ (L2↔L1境界)
                    </TermTip>
                  </label>
                  <input
                    id="loss-huber-delta"
                    type="number"
                    className="input mono"
                    min={0.05}
                    max={10}
                    step={0.05}
                    value={value.huber_delta}
                    onChange={(e) => patch({ huber_delta: Math.max(0.05, Number(e.target.value)) })}
                  />
                </div>
              )}
              <div className="loss-term-row">
                <label>
                  <TermTip
                    title="Charbonnier Loss"
                    tip="滑らかな L1 近似 √(e² + ε²)。誤差 0 付近でも微分可能で勾配が暴れにくいため、純 MAE より学習が安定しやすい利点があります。"
                  >
                    Charbonnier
                  </TermTip>
                </label>
                <input
                  type="number"
                  className="input mono"
                  min={0}
                  max={10}
                  step={0.1}
                  value={value.charbonnier_weight}
                  onChange={(e) => patch({ charbonnier_weight: Math.max(0, Number(e.target.value)) })}
                />
              </div>
              <div className="loss-term-row">
                <label>
                  <TermTip
                    title="Spectral Loss (東西 FFT)"
                    tip="経度方向の 1 次元フーリエ振幅スペクトルを真値に近づける損失。MSE 単体で起こりがちな「高波数成分（細いトラフ・前線）の減衰・ぼやけ」を抑えます。"
                  >
                    Spectral (FFT)
                  </TermTip>
                </label>
                <input
                  type="number"
                  className="input mono"
                  min={0}
                  max={5}
                  step={0.05}
                  value={value.spectral_weight}
                  onChange={(e) => patch({ spectral_weight: Math.max(0, Number(e.target.value)) })}
                />
              </div>
              {value.spectral_weight > 0 && (
                <div className="loss-term-row sub">
                  <label>
                    <TermTip
                      title="強調波数帯"
                      tip="東西波数 k のどのスケールを重視するか指定します。総観規模 (k≥3) は温帯低気圧・ロスビー波、高波数 (k≥6) は前線や小規模渦の解像度維持に効きます。"
                    >
                      └ 強調波数帯
                    </TermTip>
                  </label>
                  <select
                    className="select"
                    style={{ fontSize: 10.5, padding: '2px 5px' }}
                    value={value.spectral_band}
                    onChange={(e) => patch({ spectral_band: e.target.value as LossConfig['spectral_band'] })}
                  >
                    <option value="all">全波数均等</option>
                    <option value="synoptic">総観規模 (k≥3 2倍)</option>
                    <option value="high">高波数 (k≥6 3倍)</option>
                  </select>
                </div>
              )}
              <div className="loss-term-row">
                <label>
                  <TermTip
                    title="空間勾配損失 (∇x, ∇y)"
                    tip="隣接格子間の東西・南北差分（傾度）の誤差。等高度線の詰まり具合（地衡風速）や前線の温度傾度をシャープに保つ効果があります。"
                  >
                    空間勾配 (∇x,∇y)
                  </TermTip>
                </label>
                <input
                  type="number"
                  className="input mono"
                  min={0}
                  max={5}
                  step={0.05}
                  value={value.gradient_weight}
                  onChange={(e) => patch({ gradient_weight: Math.max(0, Number(e.target.value)) })}
                />
              </div>
              <div className="loss-term-row">
                <label>
                  <TermTip
                    title="活動度保存 (Spatial Std)"
                    tip="予測場の空間標準偏差を真値に近づける正則化項。Verification の Activity Ratio が 1.0 を下回って予報が平坦化するのを防ぎます。"
                  >
                    活動度 (Std保存)
                  </TermTip>
                </label>
                <input
                  type="number"
                  className="input mono"
                  min={0}
                  max={5}
                  step={0.05}
                  value={value.activity_weight}
                  onChange={(e) => patch({ activity_weight: Math.max(0, Number(e.target.value)) })}
                />
              </div>

              <div className="loss-term-row" style={{ marginTop: 4, paddingTop: 5, borderTop: '1px dashed var(--border)' }}>
                <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={value.use_lat_weight}
                    onChange={(e) => patch({ use_lat_weight: e.target.checked })}
                  />
                  <TermTip
                    title="面積重み cos(lat)"
                    tip="等緯度経度格子では高緯度ほど 1 格子の実面積が狭くなります（面積 ∝ cos(緯度)）。ON にすると球面上の実面積に比例した重み（平均 1 正規化）で評価し、極域の過大評価を防ぎます（WeatherBench 標準）。"
                  >
                    面積重み cos(lat)
                  </TermTip>
                </label>
              </div>

              {variables.length > 1 && (
                <div style={{ marginTop: 4, paddingTop: 5, borderTop: '1px dashed var(--border)' }}>
                  <span style={{ fontSize: 10, fontWeight: 600, color: 'var(--ink-muted)', display: 'block', marginBottom: 4 }}>
                    <TermTip
                      title="変数別ウェイト"
                      tip="複数の予報変数を同時学習するとき、特定変数の誤差を強調・抑制するための倍率です（標準化空間で適用）。"
                    >
                      変数別ウェイト
                    </TermTip>
                  </span>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
                    {variables.map((v) => (
                      <div key={v} className="loss-var-weight">
                        <span className="mono">{v}</span>
                        <input
                          type="number"
                          className="input mono"
                          min={0}
                          max={10}
                          step={0.1}
                          value={value.variable_weights?.[v] ?? 1.0}
                          onChange={(e) =>
                            patch({
                              variable_weights: {
                                ...(value.variable_weights ?? {}),
                                [v]: Math.max(0, Number(e.target.value)),
                              },
                            })
                          }
                        />
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ display: 'flex', gap: 5, alignItems: 'center' }}>
                <input
                  id="custom-loss-name"
                  type="text"
                  className="input"
                  style={{ fontSize: 11, padding: '4px 6px' }}
                  placeholder="カスタム Loss 名 (例: ExtremeHuber)"
                  value={value.custom_name}
                  onChange={(e) => patch({ custom_name: e.target.value })}
                />
                <button
                  type="button"
                  className="btn btn-sm"
                  title="大きいエディタで編集"
                  onClick={() => setCodeModalOpen(true)}
                >
                  <Maximize2 size={11} />
                </button>
              </div>
              <textarea
                id="custom-loss-code"
                className="custom-loss-textarea mono"
                rows={8}
                spellCheck={false}
                value={value.custom_code}
                onChange={(e) => patch({ custom_code: e.target.value })}
              />
              <div style={{ fontSize: 9.5, color: 'var(--ink-muted)', lineHeight: 1.35 }}>
                利用可能: <code>torch</code>, <code>F</code>, <code>nn</code>, <code>ctx["lat_w" | "var_w" | "step_w" | "lats_deg" | "lons_deg" | "zonal_grad" | "meridional_grad" | "zonal_fft_abs"]</code>
              </div>
            </div>
          )}

          {health.torch_available && (
            <button
              id="btn-loss-dry-run"
              type="button"
              className="btn btn-sm"
              disabled={testing}
              onClick={runDryTest}
            >
              <FlaskConical size={11} />
              {testing ? 'Loss テスト中...' : 'Loss Dry-Run 検証（勾配・NaNチェック）'}
            </button>
          )}

          {dryRes && (
            <div className={`diag-card ${dryRes.ok ? 'ok' : 'error'}`} style={{ padding: '6px 8px' }}>
              <strong style={{ fontSize: 10.5 }}>{dryRes.ok ? 'Loss Dry-Run OK' : 'Loss エラー'}</strong>
              <p className="mono" style={{ fontSize: 9.5, wordBreak: 'break-word' }}>
                {dryRes.ok ? dryRes.message : dryRes.error}
              </p>
            </div>
          )}
        </>
      )}

      {/* Expanded Python Editor Modal */}
      {codeModalOpen && (
        <div className="modal-backdrop" onClick={() => setCodeModalOpen(false)}>
          <div className="modal-box" style={{ maxWidth: 820 }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <h3>カスタム PyTorch Loss エディタ — {value.custom_name || 'custom_loss'}</h3>
              <div style={{ display: 'flex', gap: 6 }}>
                {health.torch_available && (
                  <button type="button" className="btn btn-sm btn-primary" disabled={testing} onClick={runDryTest}>
                    <FlaskConical size={12} />
                    {testing ? '検証中...' : 'Dry-Run 検証'}
                  </button>
                )}
                <button type="button" className="btn btn-sm btn-ghost" onClick={() => setCodeModalOpen(false)}>
                  <X size={15} />
                </button>
              </div>
            </div>
            <div style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <textarea
                className="custom-loss-textarea mono"
                style={{ minHeight: 360, fontSize: 12 }}
                spellCheck={false}
                value={value.custom_code}
                onChange={(e) => patch({ custom_code: e.target.value })}
              />
              {dryRes && (
                <div className={`diag-card ${dryRes.ok ? 'ok' : 'error'}`}>
                  <strong>{dryRes.ok ? 'Loss Dry-Run OK' : 'Loss エラー'}</strong>
                  <p className="mono" style={{ fontSize: 11 }}>{dryRes.ok ? dryRes.message : dryRes.error}</p>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
