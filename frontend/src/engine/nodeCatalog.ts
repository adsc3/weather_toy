import type { SpatialDomain } from '../types/modelIr';

export interface HandleDef {
  id: string;
  label?: string;
}

export interface ParamFieldDef {
  key: string;
  label: string;
  type: 'number' | 'select' | 'boolean';
  options?: { value: string | number; label: string }[];
  min?: number;
  max?: number;
  step?: number;
}

export type DomainKind = SpatialDomain | 'Any';

export const DOMAIN_EDGE_COLOR: Record<DomainKind, string> = {
  Grid: '#0b66a3', // CUD / Okabe-Ito Blue
  Tokens: '#b45d00', // CUD / Okabe-Ito Warm Orange
  Mesh: '#007a5a', // CUD / Okabe-Ito Bluish Green
  Spectral: '#8e3572', // CUD Reddish-Purple
  Any: '#52657a', // Neutral Slate
};

export interface OpMeta {
  op: string;
  category: '入出力' | '空間変換' | '正規化' | '空間ミキサー' | 'チャネル変換' | '経路・合流' | 'コンテナ';
  shortLabel: string;
  domain: DomainKind;
  inDomain?: DomainKind;
  outDomain?: DomainKind;
  acceptDomains?: SpatialDomain[];
  inputs: HandleDef[];
  outputs: HandleDef[];
  defaultParams: Record<string, string | number | boolean>;
  paramFields: ParamFieldDef[];
  allowInMacro?: boolean;
  allowInSubgraph?: boolean;
  description: string;
}

export function getOpDomains(op: string): { inDomain: DomainKind; outDomain: DomainKind } {
  const meta = NODE_CATALOG[op];
  if (!meta) return { inDomain: 'Any', outDomain: 'Any' };
  return {
    inDomain: meta.inDomain ?? meta.domain,
    outDomain: meta.outDomain ?? meta.domain,
  };
}

export function opAcceptsDomain(op: string, dom: SpatialDomain): boolean {
  const meta = NODE_CATALOG[op];
  if (!meta) return true;
  if (meta.acceptDomains && meta.acceptDomains.length > 0) {
    return meta.acceptDomains.includes(dom);
  }
  const { inDomain } = getOpDomains(op);
  return inDomain === 'Any' || inDomain === dom;
}

export const NODE_CATALOG: Record<string, OpMeta> = {
  WeatherInput: {
    op: 'WeatherInput',
    category: '入出力',
    shortLabel: 'WeatherInput',
    domain: 'Grid',
    inputs: [],
    outputs: [
      { id: 'x', label: 'x' },
      { id: 'prog_last', label: 'prog_last' },
    ],
    defaultParams: { history_steps: 2, static: true, forcing: true },
    paramFields: [],
    allowInMacro: true,
    allowInSubgraph: false,
    description: '予報変数・静的場・既知強制力を結合して 2D 格子 (Grid) として出力します。',
  },
  ForecastHead: {
    op: 'ForecastHead',
    category: '入出力',
    shortLabel: 'ForecastHead',
    domain: 'Grid',
    inputs: [
      { id: 'delta', label: 'delta' },
      { id: 'base', label: 'base' },
    ],
    outputs: [],
    defaultParams: { mode: 'residual_diff_norm' },
    paramFields: [
      {
        key: 'mode',
        label: '予測ヘッド形式',
        type: 'select',
        options: [
          { value: 'residual_diff_norm', label: 'residual_diff_norm（推奨）' },
          { value: 'residual_raw', label: 'residual（生差分加算）' },
          { value: 'direct', label: 'direct（直接予測）' },
        ],
      },
    ],
    allowInMacro: true,
    allowInSubgraph: false,
    description: 'Grid 入力から差分の標準化スケールで残差加算、または直接 x_{t+1} を出力します。',
  },
  Input: {
    op: 'Input',
    category: '入出力',
    shortLabel: 'Input',
    domain: 'Any',
    inputs: [],
    outputs: [{ id: 'out' }],
    defaultParams: { port: 'in' },
    paramFields: [],
    allowInMacro: false,
    allowInSubgraph: false,
    description: 'サブグラフ入力ポート（親から渡される型をそのまま引き継ぎます）。',
  },
  Output: {
    op: 'Output',
    category: '入出力',
    shortLabel: 'Output',
    domain: 'Any',
    inputs: [{ id: 'in' }],
    outputs: [],
    defaultParams: { port: 'out' },
    paramFields: [],
    allowInMacro: false,
    allowInSubgraph: false,
    description: 'サブグラフ出力ポート。',
  },
  Subgraph: {
    op: 'Subgraph',
    category: 'コンテナ',
    shortLabel: 'Subgraph',
    domain: 'Any',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { ref: '' },
    paramFields: [],
    allowInMacro: false,
    allowInSubgraph: false,
    description: 'ダブルクリックで内部 DAG を編集できます。',
  },
  RepeatBlock: {
    op: 'RepeatBlock',
    category: 'コンテナ',
    shortLabel: 'RepeatBlock',
    domain: 'Any',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { ref: '', repeat: 4, share_weights: false },
    paramFields: [
      { key: 'repeat', label: '繰り返し回数 (N)', type: 'number', min: 1, max: 12, step: 1 },
      { key: 'share_weights', label: '重み共有 (Weight Sharing)', type: 'boolean' },
    ],
    allowInMacro: false,
    allowInSubgraph: false,
    description: 'サブグラフを N 回積層します。「Repeat展開」で個別編集も可能です。',
  },
  PatchEmbed: {
    op: 'PatchEmbed',
    category: '空間変換',
    shortLabel: 'PatchEmbed',
    domain: 'Grid',
    inDomain: 'Grid',
    outDomain: 'Tokens',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { patch_size: 2, embed_dim: 128, pos_embed: 'sin2d' },
    paramFields: [
      {
        key: 'patch_size',
        label: 'パッチサイズ',
        type: 'select',
        options: [
          { value: 2, label: '2×2（64×32推奨）' },
          { value: 4, label: '4×4（128×64推奨）' },
          { value: 8, label: '8×8（240×121推奨）' },
          { value: 16, label: '16×16（超軽量）' },
        ],
      },
      { key: 'embed_dim', label: '埋め込み次元 D', type: 'number', min: 32, max: 512, step: 32 },
      {
        key: 'pos_embed',
        label: '位置エンコーディング',
        type: 'select',
        options: [
          { value: 'sin2d', label: 'sin2d（固定2D）' },
          { value: 'learned', label: 'learned（学習）' },
          { value: 'none', label: 'なし' },
        ],
      },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: 'Grid [B, H, W, D] をパッチ分割して Tokens [B, N, D] へ変換します（奇数緯度は自動パディング）。',
  },
  Unpatchify: {
    op: 'Unpatchify',
    category: '空間変換',
    shortLabel: 'Unpatchify',
    domain: 'Tokens',
    inDomain: 'Tokens',
    outDomain: 'Grid',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { patch_size: 2, out_dim: 64 },
    paramFields: [
      {
        key: 'patch_size',
        label: 'パッチサイズ',
        type: 'select',
        options: [
          { value: 2, label: '2×2' },
          { value: 4, label: '4×4' },
          { value: 8, label: '8×8' },
          { value: 16, label: '16×16' },
        ],
      },
      { key: 'out_dim', label: '出力チャネル D', type: 'number', min: 16, max: 256, step: 16 },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: 'Tokens [B, N, D] を元の解像度 Grid [B, Lat, Lon, D] へ復元します（パディング分を自動クロップ）。',
  },
  GridToTokens: {
    op: 'GridToTokens',
    category: '空間変換',
    shortLabel: 'Grid→Tokens',
    domain: 'Grid',
    inDomain: 'Grid',
    outDomain: 'Tokens',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { pos_embed: 'sin2d' },
    paramFields: [
      {
        key: 'pos_embed',
        label: '位置エンコーディング',
        type: 'select',
        options: [
          { value: 'sin2d', label: 'sin2d（固定2D）' },
          { value: 'learned', label: 'learned（学習）' },
          { value: 'none', label: 'なし（純粋Reshape）' },
        ],
      },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: 'パッチ分割なしで Grid [B, H, W, D] を Tokens [B, H×W, D] へ純粋 Reshape 変換します。',
  },
  TokensToGrid: {
    op: 'TokensToGrid',
    category: '空間変換',
    shortLabel: 'Tokens→Grid',
    domain: 'Tokens',
    inDomain: 'Tokens',
    outDomain: 'Grid',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { scale_div: 'auto' },
    paramFields: [
      {
        key: 'scale_div',
        label: '復元解像度 (÷倍率)',
        type: 'select',
        options: [
          { value: 'auto', label: '自動一致（推奨）' },
          { value: 1, label: '÷1（フル解像度）' },
          { value: 2, label: '÷2（Downsample 1段後）' },
          { value: 4, label: '÷4（Downsample 2段後）' },
          { value: 8, label: '÷8（Downsample 3段後）' },
        ],
      },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: 'Tokens [B, H×W, D] を 2D Grid [B, H, W, D] へ純粋 Reshape 復元します。',
  },
  GridToMesh: {
    op: 'GridToMesh',
    category: '空間変換',
    shortLabel: 'Grid→Mesh',
    domain: 'Grid',
    inDomain: 'Grid',
    outDomain: 'Mesh',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { mesh_level: 3, embed_dim: 96, k_neighbors: 3 },
    paramFields: [
      {
        key: 'mesh_level',
        label: '正二十面体細分割レベル',
        type: 'select',
        options: [
          { value: 1, label: 'Level 1（42 頂点・超軽量）' },
          { value: 2, label: 'Level 2（162 頂点・軽量）' },
          { value: 3, label: 'Level 3（642 頂点・64×32〜高解像度 推奨）' },
        ],
      },
      { key: 'embed_dim', label: '埋め込み次元 D', type: 'number', min: 32, max: 512, step: 32 },
      { key: 'k_neighbors', label: '接続近傍数 k', type: 'number', min: 1, max: 6, step: 1 },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '緯度経度 Grid [B, H, W, D] を単位球上の正二十面体メッシュ Mesh [B, V, D] へ射影します（GraphCast Encoder）。',
  },
  MeshToGrid: {
    op: 'MeshToGrid',
    category: '空間変換',
    shortLabel: 'Mesh→Grid',
    domain: 'Mesh',
    inDomain: 'Mesh',
    outDomain: 'Grid',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { out_dim: 64, k_neighbors: 3 },
    paramFields: [
      { key: 'out_dim', label: '出力チャネル D', type: 'number', min: 16, max: 256, step: 16 },
      { key: 'k_neighbors', label: '参照近傍数 k', type: 'number', min: 1, max: 6, step: 1 },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '正二十面体メッシュ Mesh [B, V, D] を距離重み付き Message Passing で緯度経度 Grid [B, Lat, Lon, D] へ復元します（GraphCast Decoder）。',
  },
  GridDownsample: {
    op: 'GridDownsample',
    category: '空間変換',
    shortLabel: 'GridDownsample',
    domain: 'Grid',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { scale: 2, out_dim: 128 },
    paramFields: [
      { key: 'scale', label: '縮小倍率', type: 'select', options: [{ value: 2, label: '÷2' }] },
      { key: 'out_dim', label: '出力チャネル D', type: 'number', min: 32, max: 512, step: 32 },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: 'Stride 畳み込みで空間解像度を半分に圧縮します。',
  },
  GridUpsample: {
    op: 'GridUpsample',
    category: '空間変換',
    shortLabel: 'GridUpsample',
    domain: 'Grid',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { scale: 2, out_dim: 64 },
    paramFields: [
      { key: 'scale', label: '拡大倍率', type: 'select', options: [{ value: 2, label: '×2' }] },
      { key: 'out_dim', label: '出力チャネル D', type: 'number', min: 16, max: 256, step: 16 },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: 'Bilinear 補間と線形射影で格子を拡大します。',
  },
  LayerNorm: {
    op: 'LayerNorm',
    category: '正規化',
    shortLabel: 'LayerNorm',
    domain: 'Any',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { eps: 1e-5 },
    paramFields: [{ key: 'eps', label: 'epsilon', type: 'number', min: 1e-7, max: 1e-3, step: 1e-5 }],
    allowInMacro: false,
    allowInSubgraph: true,
    description: 'Channel-Last の末尾次元 D を正規化（全ドメイン共通）。',
  },
  RMSNorm: {
    op: 'RMSNorm',
    category: '正規化',
    shortLabel: 'RMSNorm',
    domain: 'Any',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { eps: 1e-6 },
    paramFields: [{ key: 'eps', label: 'epsilon', type: 'number', min: 1e-7, max: 1e-3, step: 1e-6 }],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '平均引きを省いた軽量・高速な正規化層。',
  },
  GroupNorm: {
    op: 'GroupNorm',
    category: '正規化',
    shortLabel: 'GroupNorm',
    domain: 'Any',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { groups: 8 },
    paramFields: [{ key: 'groups', label: 'groups', type: 'number', min: 1, max: 32, step: 1 }],
    allowInMacro: false,
    allowInSubgraph: true,
    description: 'チャネルをグループ分けして正規化します。',
  },
  Dropout: {
    op: 'Dropout',
    category: '正規化',
    shortLabel: 'Dropout',
    domain: 'Any',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { p: 0.1 },
    paramFields: [{ key: 'p', label: 'ドロップ率 p', type: 'number', min: 0, max: 0.5, step: 0.05 }],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '学習時の過学習を抑える正則化（全ドメイン共通）。',
  },
  MultiHeadSelfAttention: {
    op: 'MultiHeadSelfAttention',
    category: '空間ミキサー',
    shortLabel: 'MultiHeadAttn',
    domain: 'Tokens',
    acceptDomains: ['Tokens', 'Mesh'],
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { heads: 4, dropout: 0.0 },
    paramFields: [
      { key: 'heads', label: 'Attention Heads', type: 'number', min: 1, max: 16, step: 1 },
      { key: 'dropout', label: 'Dropout', type: 'number', min: 0, max: 0.4, step: 0.05 },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '全要素間の大域相関を計算する Self-Attention（SDPA・Tokens / Mesh 両対応: ViT / AIFS 系）。',
  },
  CircularConv2d: {
    op: 'CircularConv2d',
    category: '空間ミキサー',
    shortLabel: 'CircularConv2d',
    domain: 'Grid',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { kernel_size: 3, out_dim: 128, pad_mode: 'spherical', dilation: 1, depthwise: false },
    paramFields: [
      {
        key: 'pad_mode',
        label: '境界パディング',
        type: 'select',
        options: [
          { value: 'spherical', label: 'spherical（極越え反転）' },
          { value: 'cylindrical', label: 'cylindrical（経度周期）' },
          { value: 'zero', label: 'zero（継ぎ目発生）' },
        ],
      },
      {
        key: 'kernel_size',
        label: 'カーネルサイズ',
        type: 'select',
        options: [
          { value: 3, label: '3×3' },
          { value: 5, label: '5×5' },
          { value: 7, label: '7×7（ConvNeXt向け）' },
        ],
      },
      {
        key: 'dilation',
        label: 'Dilation（受容野拡大）',
        type: 'select',
        options: [
          { value: 1, label: '1（標準）' },
          { value: 2, label: '2（広域）' },
        ],
      },
      { key: 'depthwise', label: 'Depthwise Conv（チャネル独立）', type: 'boolean' },
      { key: 'out_dim', label: '出力チャネル D（Depthwise時は入力と同値）', type: 'number', min: 16, max: 512, step: 16 },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '球面境界条件に対応した 2D 畳み込み層（Depthwise / 7×7 / Dilation 対応）。',
  },
  SpectralConv2d: {
    op: 'SpectralConv2d',
    category: '空間ミキサー',
    shortLabel: 'SpectralConv2d',
    domain: 'Grid',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { modes_lat: 12, modes_lon: 20, hidden_dim: 128 },
    paramFields: [
      { key: 'modes_lat', label: '緯度波数モード', type: 'number', min: 4, max: 32, step: 2 },
      { key: 'modes_lon', label: '経度波数モード', type: 'number', min: 4, max: 32, step: 2 },
      { key: 'hidden_dim', label: '隠れ次元', type: 'number', min: 32, max: 256, step: 32 },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '2D FFT 空間で全地球の波数成分を混合（AFNO/FNO 系）。',
  },
  MeshGraphConv: {
    op: 'MeshGraphConv',
    category: '空間ミキサー',
    shortLabel: 'MeshGraphConv',
    domain: 'Mesh',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { multimesh: false, aggr: 'mean' },
    paramFields: [
      { key: 'multimesh', label: 'Multi-Mesh（階層長距離エッジ）', type: 'boolean' },
      {
        key: 'aggr',
        label: '集約方式',
        type: 'select',
        options: [
          { value: 'mean', label: 'mean（平均・安定）' },
          { value: 'sum', label: 'sum（総和）' },
        ],
      },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '球面正二十面体メッシュ上で Message Passing を行う GNN 層（GraphCast Processor・メッシュ細分割レベルは入力から自動追従）。',
  },
  Activation: {
    op: 'Activation',
    category: 'チャネル変換',
    shortLabel: 'Activation',
    domain: 'Any',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { act: 'gelu' },
    paramFields: [
      {
        key: 'act',
        label: '活性化関数',
        type: 'select',
        options: [
          { value: 'gelu', label: 'GELU' },
          { value: 'silu', label: 'SiLU' },
          { value: 'relu', label: 'ReLU' },
          { value: 'tanh', label: 'Tanh' },
        ],
      },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '単体の活性化関数（Conv→Norm→Act→Conv の ResNet ブロック構築等に利用）。',
  },
  MLP: {
    op: 'MLP',
    category: 'チャネル変換',
    shortLabel: 'MLP',
    domain: 'Any',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { ratio: 4, act: 'gelu', out_dim: 128 },
    paramFields: [
      { key: 'ratio', label: '拡張倍率', type: 'number', min: 1, max: 6, step: 0.5 },
      {
        key: 'act',
        label: '活性化関数',
        type: 'select',
        options: [
          { value: 'gelu', label: 'GELU' },
          { value: 'silu', label: 'SiLU' },
          { value: 'swiglu', label: 'SwiGLU' },
        ],
      },
      { key: 'out_dim', label: '出力次元 D', type: 'number', min: 16, max: 512, step: 16 },
    ],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '点ごとのチャネル MLP（Grid / Tokens / Mesh 共通）。',
  },
  Linear: {
    op: 'Linear',
    category: 'チャネル変換',
    shortLabel: 'Linear',
    domain: 'Any',
    inputs: [{ id: 'in' }],
    outputs: [{ id: 'out' }],
    defaultParams: { out_dim: 128 },
    paramFields: [{ key: 'out_dim', label: '出力次元 D', type: 'number', min: 16, max: 512, step: 16 }],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '末尾チャネル次元の線形射影。',
  },
  Add: {
    op: 'Add',
    category: '経路・合流',
    shortLabel: 'Add',
    domain: 'Any',
    inputs: [
      { id: 'a', label: 'a' },
      { id: 'b', label: 'b' },
    ],
    outputs: [{ id: 'out' }],
    defaultParams: {},
    paramFields: [],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '残差接続（要素ごとの加算 a + b）。',
  },
  LayerScaleAdd: {
    op: 'LayerScaleAdd',
    category: '経路・合流',
    shortLabel: 'LayerScaleAdd',
    domain: 'Any',
    inputs: [
      { id: 'a', label: 'a' },
      { id: 'b', label: 'b' },
    ],
    outputs: [{ id: 'out' }],
    defaultParams: { init_value: 0.01 },
    paramFields: [{ key: 'init_value', label: '初期スケール γ', type: 'number', min: 0.0001, max: 1, step: 0.01 }],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '学習可能係数 γ 付きの残差加算（a + γ * b）。',
  },
  Concat: {
    op: 'Concat',
    category: '経路・合流',
    shortLabel: 'Concat',
    domain: 'Any',
    inputs: [
      { id: 'a', label: 'a' },
      { id: 'b', label: 'b' },
    ],
    outputs: [{ id: 'out' }],
    defaultParams: {},
    paramFields: [],
    allowInMacro: false,
    allowInSubgraph: true,
    description: '末尾チャネル方向にテンソルを連結します。',
  },
};

export const PALETTE_CATEGORIES: Array<OpMeta['category']> = [
  '正規化',
  '空間ミキサー',
  'チャネル変換',
  '経路・合流',
  '空間変換',
];

export function formatParamSummary(op: string, params: Record<string, string | number | boolean>): string {
  switch (op) {
    case 'PatchEmbed':
      return `${params.patch_size ?? 2}×${params.patch_size ?? 2} · D=${params.embed_dim ?? 128} · ${params.pos_embed ?? 'sin2d'}`;
    case 'Unpatchify':
      return `${params.patch_size ?? 2}×${params.patch_size ?? 2} → D=${params.out_dim ?? 64}`;
    case 'GridToTokens':
      return `Reshape · pos=${params.pos_embed ?? 'sin2d'}`;
    case 'TokensToGrid':
      return params.scale_div && params.scale_div !== 'auto' ? `Reshape · ÷${params.scale_div}` : 'Reshape · auto';
    case 'GridToMesh': {
      const lvl = Math.max(1, Math.min(3, Math.round(Number(params.mesh_level ?? 2))));
      const v = 10 * 4 ** lvl + 2;
      return `Ico L${lvl} (${v}v) · D=${params.embed_dim ?? 128} · k=${params.k_neighbors ?? 3}`;
    }
    case 'MeshGraphConv': {
      const mm = params.multimesh === undefined ? true : Boolean(params.multimesh);
      return `${mm ? 'Multi-Mesh' : 'Single-Mesh'} · ${params.aggr ?? 'mean'}`;
    }
    case 'MeshToGrid':
      return `→ D=${params.out_dim ?? 64} · k=${params.k_neighbors ?? 3}`;
    case 'Activation':
      return String(params.act ?? 'gelu').toUpperCase();
    case 'Dropout':
      return `p=${params.p ?? 0.1}`;
    case 'MultiHeadSelfAttention':
      return `heads=${params.heads ?? 4} · drop=${params.dropout ?? 0}`;
    case 'CircularConv2d': {
      const k = params.kernel_size ?? 3;
      const dil = Number(params.dilation ?? 1);
      const dw = Boolean(params.depthwise);
      const parts = [`k=${k}${dil > 1 ? ` (d=${dil})` : ''}`];
      parts.push(dw ? 'DW' : `D=${params.out_dim ?? 128}`);
      parts.push(String(params.pad_mode ?? 'spherical'));
      return parts.join(' · ');
    }
    case 'SpectralConv2d':
      return `modes=${params.modes_lat ?? 12}×${params.modes_lon ?? 20}`;
    case 'MLP':
      return `×${params.ratio ?? 4} · ${String(params.act ?? 'gelu').toUpperCase()}`;
    case 'Linear':
      return `→ D=${params.out_dim ?? 128}`;
    case 'GridDownsample':
      return `÷${params.scale ?? 2} · D=${params.out_dim ?? 128}`;
    case 'GridUpsample':
      return `×${params.scale ?? 2} · D=${params.out_dim ?? 64}`;
    case 'RepeatBlock':
      return `${params.ref} · ×${params.repeat ?? 4}${params.share_weights ? ' (共有)' : ''}`;
    case 'Subgraph':
      return `ref: ${params.ref}`;
    case 'ForecastHead':
      return String(params.mode ?? 'residual_diff_norm');
    case 'WeatherInput':
      return `hist=${params.history_steps ?? 2}`;
    case 'LayerScaleAdd':
      return `γ₀=${params.init_value ?? 0.01}`;
    case 'GroupNorm':
      return `groups=${params.groups ?? 8}`;
    default:
      return '';
  }
}
