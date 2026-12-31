import type { ModelIR } from '../types/modelIr';

export const BUILTIN_PRESETS: ModelIR[] = [
  {
    schema_version: '0.1',
    name: 'UNet型',
    description: '球面極越えパディング CircularConv2d + 本格 U-Net スキップ接続（Concat 合流）。高速・安定で入門に最適。',
    macro_graph: {
      nodes: [
        { id: 'in', op: 'WeatherInput', label: 'WeatherInput (64×32)', params: { history_steps: 2, static: true, forcing: true }, ui: { x: 40, y: 260 } },
        { id: 'stem', op: 'Subgraph', label: 'Encoder: Stem Conv', params: { ref: 'conv_stem' }, ui: { x: 350, y: 40 } },
        { id: 'down', op: 'GridDownsample', label: 'Downsample ÷2', params: { scale: 2, out_dim: 128 }, ui: { x: 660, y: 155 } },
        { id: 'proc', op: 'RepeatBlock', label: 'Processor: ConvResBlock', params: { ref: 'conv_resblock', repeat: 3, share_weights: false }, ui: { x: 970, y: 155 } },
        { id: 'up', op: 'GridUpsample', label: 'Upsample ×2', params: { scale: 2, out_dim: 64 }, ui: { x: 1280, y: 155 } },
        { id: 'skip_cat', op: 'Concat', label: 'U-Net Skip Concat', params: {}, ui: { x: 1590, y: 40 } },
        { id: 'dec', op: 'Subgraph', label: 'Decoder: Fuse Conv', params: { ref: 'conv_decoder' }, ui: { x: 1900, y: 40 } },
        { id: 'head', op: 'ForecastHead', label: 'ForecastHead', params: { mode: 'residual_diff_norm' }, ui: { x: 2210, y: 260 } },
      ],
      edges: [
        { id: 'u1', source: 'in', source_handle: 'x', target: 'stem', target_handle: 'in' },
        { id: 'u2', source: 'stem', source_handle: 'out', target: 'down', target_handle: 'in' },
        { id: 'u3', source: 'down', source_handle: 'out', target: 'proc', target_handle: 'in' },
        { id: 'u4', source: 'proc', source_handle: 'out', target: 'up', target_handle: 'in' },
        { id: 'u5', source: 'up', source_handle: 'out', target: 'skip_cat', target_handle: 'a' },
        { id: 'u_unet_skip', source: 'stem', source_handle: 'out', target: 'skip_cat', target_handle: 'b' },
        { id: 'u6', source: 'skip_cat', source_handle: 'out', target: 'dec', target_handle: 'in' },
        { id: 'u7', source: 'dec', source_handle: 'out', target: 'head', target_handle: 'delta' },
        { id: 'u_skip', source: 'in', source_handle: 'prog_last', target: 'head', target_handle: 'base' },
      ],
    },
    subgraphs: {
      conv_stem: {
        domain: 'Grid',
        nodes: [
          { id: 'ein', op: 'Input', label: 'Input', params: { port: 'in' }, ui: { x: 40, y: 140 } },
          { id: 'c1', op: 'CircularConv2d', label: 'Spherical Conv 3×3', params: { kernel_size: 3, out_dim: 64, pad_mode: 'spherical' }, ui: { x: 380, y: 140 } },
          { id: 'eout', op: 'Output', label: 'Output', params: { port: 'out' }, ui: { x: 720, y: 140 } },
        ],
        edges: [
          { id: 'ce1', source: 'ein', source_handle: 'out', target: 'c1', target_handle: 'in' },
          { id: 'ce2', source: 'c1', source_handle: 'out', target: 'eout', target_handle: 'in' },
        ],
      },
      conv_resblock: {
        domain: 'Grid',
        nodes: [
          { id: 'in', op: 'Input', label: 'Input', params: { port: 'in' }, ui: { x: 30, y: 250 } },
          { id: 'ln1', op: 'LayerNorm', label: 'LayerNorm 1', params: { eps: 1e-5 }, ui: { x: 320, y: 70 } },
          { id: 'conv', op: 'CircularConv2d', label: 'Spherical Conv 3×3', params: { kernel_size: 3, out_dim: 128, pad_mode: 'spherical' }, ui: { x: 660, y: 70 } },
          { id: 'add1', op: 'Add', label: 'Residual Add 1', params: {}, ui: { x: 1000, y: 250 } },
          { id: 'ln2', op: 'LayerNorm', label: 'LayerNorm 2', params: { eps: 1e-5 }, ui: { x: 1320, y: 70 } },
          { id: 'mlp', op: 'MLP', label: 'MLP (SiLU)', params: { ratio: 2, act: 'silu', out_dim: 128 }, ui: { x: 1660, y: 70 } },
          { id: 'add2', op: 'Add', label: 'Residual Add 2', params: {}, ui: { x: 2000, y: 250 } },
          { id: 'out', op: 'Output', label: 'Output', params: { port: 'out' }, ui: { x: 2340, y: 250 } },
        ],
        edges: [
          { id: 'cr1', source: 'in', source_handle: 'out', target: 'ln1', target_handle: 'in' },
          { id: 'cr2', source: 'ln1', source_handle: 'out', target: 'conv', target_handle: 'in' },
          { id: 'cr3', source: 'in', source_handle: 'out', target: 'add1', target_handle: 'a' },
          { id: 'cr4', source: 'conv', source_handle: 'out', target: 'add1', target_handle: 'b' },
          { id: 'cr5', source: 'add1', source_handle: 'out', target: 'ln2', target_handle: 'in' },
          { id: 'cr6', source: 'ln2', source_handle: 'out', target: 'mlp', target_handle: 'in' },
          { id: 'cr7', source: 'add1', source_handle: 'out', target: 'add2', target_handle: 'a' },
          { id: 'cr8', source: 'mlp', source_handle: 'out', target: 'add2', target_handle: 'b' },
          { id: 'cr9', source: 'add2', source_handle: 'out', target: 'out', target_handle: 'in' },
        ],
      },
      conv_decoder: {
        domain: 'Grid',
        nodes: [
          { id: 'din', op: 'Input', label: 'Input', params: { port: 'in' }, ui: { x: 40, y: 140 } },
          { id: 'c2', op: 'CircularConv2d', label: 'Spherical Conv 3×3', params: { kernel_size: 3, out_dim: 64, pad_mode: 'spherical' }, ui: { x: 380, y: 140 } },
          { id: 'dout', op: 'Output', label: 'Output', params: { port: 'out' }, ui: { x: 720, y: 140 } },
        ],
        edges: [
          { id: 'cd1', source: 'din', source_handle: 'out', target: 'c2', target_handle: 'in' },
          { id: 'cd2', source: 'c2', source_handle: 'out', target: 'dout', target_handle: 'in' },
        ],
      },
    },
  },
  {
    schema_version: '0.1',
    name: 'ViT型',
    description: 'ClimaX / Pangu 系パッチ Transformer。Pre-LN 構成・2×2 パッチ（512トークン）・学習位置埋め込み・6層・残差予測。',
    macro_graph: {
      nodes: [
        { id: 'in', op: 'WeatherInput', label: 'WeatherInput (64×32)', params: { history_steps: 2, static: true, forcing: true }, ui: { x: 40, y: 175 } },
        { id: 'enc', op: 'Subgraph', label: 'Encoder: PatchEmbed', params: { ref: 'patch_encoder' }, ui: { x: 385, y: 55 } },
        { id: 'proc', op: 'RepeatBlock', label: 'Processor: ViT Block', params: { ref: 'vit_block', repeat: 6, share_weights: false }, ui: { x: 730, y: 55 } },
        { id: 'dec', op: 'Subgraph', label: 'Decoder: Unpatchify', params: { ref: 'patch_decoder' }, ui: { x: 1075, y: 55 } },
        { id: 'head', op: 'ForecastHead', label: 'ForecastHead', params: { mode: 'residual_diff_norm' }, ui: { x: 1420, y: 175 } },
      ],
      edges: [
        { id: 'm1', source: 'in', source_handle: 'x', target: 'enc', target_handle: 'in' },
        { id: 'm2', source: 'enc', source_handle: 'out', target: 'proc', target_handle: 'in' },
        { id: 'm3', source: 'proc', source_handle: 'out', target: 'dec', target_handle: 'in' },
        { id: 'm4', source: 'dec', source_handle: 'out', target: 'head', target_handle: 'delta' },
        { id: 'm_skip', source: 'in', source_handle: 'prog_last', target: 'head', target_handle: 'base' },
      ],
    },
    subgraphs: {
      patch_encoder: {
        domain: 'Grid',
        nodes: [
          { id: 'pin', op: 'Input', label: 'Input (Grid)', params: { port: 'in' }, ui: { x: 40, y: 140 } },
          { id: 'patch', op: 'PatchEmbed', label: 'PatchEmbed 2×2', params: { patch_size: 2, embed_dim: 128, pos_embed: 'learned' }, ui: { x: 380, y: 140 } },
          { id: 'pout', op: 'Output', label: 'Output (Tokens)', params: { port: 'out' }, ui: { x: 720, y: 140 } },
        ],
        edges: [
          { id: 'pe1', source: 'pin', source_handle: 'out', target: 'patch', target_handle: 'in' },
          { id: 'pe2', source: 'patch', source_handle: 'out', target: 'pout', target_handle: 'in' },
        ],
      },
      vit_block: {
        domain: 'Tokens',
        nodes: [
          { id: 'in', op: 'Input', label: 'Input', params: { port: 'in' }, ui: { x: 30, y: 250 } },
          { id: 'ln1', op: 'LayerNorm', label: 'LayerNorm 1', params: { eps: 1e-5 }, ui: { x: 320, y: 70 } },
          { id: 'attn', op: 'MultiHeadSelfAttention', label: 'MHSA', params: { heads: 4, dropout: 0.0 }, ui: { x: 660, y: 70 } },
          { id: 'add1', op: 'Add', label: 'Residual Add 1', params: {}, ui: { x: 1000, y: 250 } },
          { id: 'ln2', op: 'LayerNorm', label: 'LayerNorm 2', params: { eps: 1e-5 }, ui: { x: 1320, y: 70 } },
          { id: 'mlp', op: 'MLP', label: 'MLP (GELU)', params: { ratio: 4, act: 'gelu', out_dim: 128 }, ui: { x: 1660, y: 70 } },
          { id: 'add2', op: 'Add', label: 'Residual Add 2', params: {}, ui: { x: 2000, y: 250 } },
          { id: 'out', op: 'Output', label: 'Output', params: { port: 'out' }, ui: { x: 2340, y: 250 } },
        ],
        edges: [
          { id: 'v1', source: 'in', source_handle: 'out', target: 'ln1', target_handle: 'in' },
          { id: 'v2', source: 'ln1', source_handle: 'out', target: 'attn', target_handle: 'in' },
          { id: 'v3', source: 'in', source_handle: 'out', target: 'add1', target_handle: 'a' },
          { id: 'v4', source: 'attn', source_handle: 'out', target: 'add1', target_handle: 'b' },
          { id: 'v5', source: 'add1', source_handle: 'out', target: 'ln2', target_handle: 'in' },
          { id: 'v6', source: 'ln2', source_handle: 'out', target: 'mlp', target_handle: 'in' },
          { id: 'v7', source: 'add1', source_handle: 'out', target: 'add2', target_handle: 'a' },
          { id: 'v8', source: 'mlp', source_handle: 'out', target: 'add2', target_handle: 'b' },
          { id: 'v9', source: 'add2', source_handle: 'out', target: 'out', target_handle: 'in' },
        ],
      },
      patch_decoder: {
        domain: 'Tokens',
        nodes: [
          { id: 'din', op: 'Input', label: 'Input (Tokens)', params: { port: 'in' }, ui: { x: 40, y: 140 } },
          { id: 'unpatch', op: 'Unpatchify', label: 'Unpatchify 2×2', params: { patch_size: 2, out_dim: 64 }, ui: { x: 380, y: 140 } },
          { id: 'dout', op: 'Output', label: 'Output (Grid)', params: { port: 'out' }, ui: { x: 720, y: 140 } },
        ],
        edges: [
          { id: 'pd1', source: 'din', source_handle: 'out', target: 'unpatch', target_handle: 'in' },
          { id: 'pd2', source: 'unpatch', source_handle: 'out', target: 'dout', target_handle: 'in' },
        ],
      },
    },
  },
  {
    schema_version: '0.1',
    name: 'GNN型',
    description: 'GraphCast 系 球面正二十面体メッシュ GNN（Ico L3: 642頂点・ローカル接平面 ENU FiLM）。極の歪みや経度の継ぎ目がない等方球面グラフ構造。',
    macro_graph: {
      nodes: [
        { id: 'in', op: 'WeatherInput', label: 'WeatherInput (64×32)', params: { history_steps: 2, static: true, forcing: true }, ui: { x: 40, y: 175 } },
        { id: 'enc', op: 'Subgraph', label: 'Encoder: Grid→Mesh', params: { ref: 'mesh_encoder' }, ui: { x: 385, y: 55 } },
        { id: 'proc', op: 'RepeatBlock', label: 'Processor: GNN Block', params: { ref: 'gnn_block', repeat: 6, share_weights: false }, ui: { x: 730, y: 55 } },
        { id: 'dec', op: 'Subgraph', label: 'Decoder: Mesh→Grid', params: { ref: 'mesh_decoder' }, ui: { x: 1075, y: 55 } },
        { id: 'head', op: 'ForecastHead', label: 'ForecastHead', params: { mode: 'residual_diff_norm' }, ui: { x: 1420, y: 175 } },
      ],
      edges: [
        { id: 'g1', source: 'in', source_handle: 'x', target: 'enc', target_handle: 'in' },
        { id: 'g2', source: 'enc', source_handle: 'out', target: 'proc', target_handle: 'in' },
        { id: 'g3', source: 'proc', source_handle: 'out', target: 'dec', target_handle: 'in' },
        { id: 'g4', source: 'dec', source_handle: 'out', target: 'head', target_handle: 'delta' },
        { id: 'g_skip', source: 'in', source_handle: 'prog_last', target: 'head', target_handle: 'base' },
      ],
    },
    subgraphs: {
      mesh_encoder: {
        domain: 'Grid',
        nodes: [
          { id: 'min', op: 'Input', label: 'Input (Grid)', params: { port: 'in' }, ui: { x: 40, y: 140 } },
          { id: 'g2m', op: 'GridToMesh', label: 'Grid→Mesh (Ico L3)', params: { mesh_level: 3, embed_dim: 96, k_neighbors: 3 }, ui: { x: 380, y: 140 } },
          { id: 'mout', op: 'Output', label: 'Output (Mesh)', params: { port: 'out' }, ui: { x: 720, y: 140 } },
        ],
        edges: [
          { id: 'me1', source: 'min', source_handle: 'out', target: 'g2m', target_handle: 'in' },
          { id: 'me2', source: 'g2m', source_handle: 'out', target: 'mout', target_handle: 'in' },
        ],
      },
      gnn_block: {
        domain: 'Mesh',
        nodes: [
          { id: 'in', op: 'Input', label: 'Input (Mesh)', params: { port: 'in' }, ui: { x: 30, y: 250 } },
          { id: 'ln1', op: 'LayerNorm', label: 'LayerNorm 1', params: { eps: 1e-5 }, ui: { x: 320, y: 70 } },
          { id: 'mpnn', op: 'MeshGraphConv', label: 'MeshGraphConv', params: { multimesh: false, aggr: 'mean' }, ui: { x: 660, y: 70 } },
          { id: 'add1', op: 'Add', label: 'Residual Add 1', params: {}, ui: { x: 1000, y: 250 } },
          { id: 'ln2', op: 'LayerNorm', label: 'LayerNorm 2', params: { eps: 1e-5 }, ui: { x: 1320, y: 70 } },
          { id: 'mlp', op: 'MLP', label: 'MLP (SiLU)', params: { ratio: 2, act: 'silu', out_dim: 96 }, ui: { x: 1660, y: 70 } },
          { id: 'add2', op: 'Add', label: 'Residual Add 2', params: {}, ui: { x: 2000, y: 250 } },
          { id: 'out', op: 'Output', label: 'Output (Mesh)', params: { port: 'out' }, ui: { x: 2340, y: 250 } },
        ],
        edges: [
          { id: 'gn1', source: 'in', source_handle: 'out', target: 'ln1', target_handle: 'in' },
          { id: 'gn2', source: 'ln1', source_handle: 'out', target: 'mpnn', target_handle: 'in' },
          { id: 'gn3', source: 'in', source_handle: 'out', target: 'add1', target_handle: 'a' },
          { id: 'gn4', source: 'mpnn', source_handle: 'out', target: 'add1', target_handle: 'b' },
          { id: 'gn5', source: 'add1', source_handle: 'out', target: 'ln2', target_handle: 'in' },
          { id: 'gn6', source: 'ln2', source_handle: 'out', target: 'mlp', target_handle: 'in' },
          { id: 'gn7', source: 'add1', source_handle: 'out', target: 'add2', target_handle: 'a' },
          { id: 'gn8', source: 'mlp', source_handle: 'out', target: 'add2', target_handle: 'b' },
          { id: 'gn9', source: 'add2', source_handle: 'out', target: 'out', target_handle: 'in' },
        ],
      },
      mesh_decoder: {
        domain: 'Mesh',
        nodes: [
          { id: 'din', op: 'Input', label: 'Input (Mesh)', params: { port: 'in' }, ui: { x: 40, y: 140 } },
          { id: 'm2g', op: 'MeshToGrid', label: 'Mesh→Grid', params: { out_dim: 64, k_neighbors: 3 }, ui: { x: 380, y: 140 } },
          { id: 'dout', op: 'Output', label: 'Output (Grid)', params: { port: 'out' }, ui: { x: 720, y: 140 } },
        ],
        edges: [
          { id: 'md1', source: 'din', source_handle: 'out', target: 'm2g', target_handle: 'in' },
          { id: 'md2', source: 'm2g', source_handle: 'out', target: 'dout', target_handle: 'in' },
        ],
      },
    },
  },
  {
    schema_version: '0.1',
    name: 'AFNO型',
    description: 'FourCastNet 系 2D FFT 波数別スペクトル混合（AFNO/FNO）。正負緯度波数と全地球の周期境界を自然に扱うモデル。',
    macro_graph: {
      nodes: [
        { id: 'in', op: 'WeatherInput', label: 'WeatherInput (64×32)', params: { history_steps: 2, static: true, forcing: true }, ui: { x: 40, y: 175 } },
        { id: 'enc', op: 'Subgraph', label: 'Encoder: Grid Lift', params: { ref: 'grid_lift' }, ui: { x: 385, y: 55 } },
        { id: 'proc', op: 'RepeatBlock', label: 'Processor: AFNO Block', params: { ref: 'afno_block', repeat: 4, share_weights: false }, ui: { x: 730, y: 55 } },
        { id: 'dec', op: 'Subgraph', label: 'Decoder: Grid Proj', params: { ref: 'grid_proj' }, ui: { x: 1075, y: 55 } },
        { id: 'head', op: 'ForecastHead', label: 'ForecastHead', params: { mode: 'residual_diff_norm' }, ui: { x: 1420, y: 175 } },
      ],
      edges: [
        { id: 'a1', source: 'in', source_handle: 'x', target: 'enc', target_handle: 'in' },
        { id: 'a2', source: 'enc', source_handle: 'out', target: 'proc', target_handle: 'in' },
        { id: 'a3', source: 'proc', source_handle: 'out', target: 'dec', target_handle: 'in' },
        { id: 'a4', source: 'dec', source_handle: 'out', target: 'head', target_handle: 'delta' },
        { id: 'a_skip', source: 'in', source_handle: 'prog_last', target: 'head', target_handle: 'base' },
      ],
    },
    subgraphs: {
      grid_lift: {
        domain: 'Grid',
        nodes: [
          { id: 'lin', op: 'Input', label: 'Input', params: { port: 'in' }, ui: { x: 40, y: 140 } },
          { id: 'lift', op: 'Linear', label: 'Linear Lift (96)', params: { out_dim: 96 }, ui: { x: 380, y: 140 } },
          { id: 'lout', op: 'Output', label: 'Output', params: { port: 'out' }, ui: { x: 720, y: 140 } },
        ],
        edges: [
          { id: 'gl1', source: 'lin', source_handle: 'out', target: 'lift', target_handle: 'in' },
          { id: 'gl2', source: 'lift', source_handle: 'out', target: 'lout', target_handle: 'in' },
        ],
      },
      afno_block: {
        domain: 'Grid',
        nodes: [
          { id: 'in', op: 'Input', label: 'Input', params: { port: 'in' }, ui: { x: 30, y: 250 } },
          { id: 'ln1', op: 'RMSNorm', label: 'RMSNorm 1', params: { eps: 1e-6 }, ui: { x: 320, y: 70 } },
          { id: 'spec', op: 'SpectralConv2d', label: 'SpectralConv (2D FFT)', params: { modes_lat: 12, modes_lon: 20, hidden_dim: 96 }, ui: { x: 660, y: 70 } },
          { id: 'add1', op: 'Add', label: 'Residual Add 1', params: {}, ui: { x: 1000, y: 250 } },
          { id: 'ln2', op: 'RMSNorm', label: 'RMSNorm 2', params: { eps: 1e-6 }, ui: { x: 1320, y: 70 } },
          { id: 'mlp', op: 'MLP', label: 'MLP (GELU)', params: { ratio: 2, act: 'gelu', out_dim: 96 }, ui: { x: 1660, y: 70 } },
          { id: 'add2', op: 'Add', label: 'Residual Add 2', params: {}, ui: { x: 2000, y: 250 } },
          { id: 'out', op: 'Output', label: 'Output', params: { port: 'out' }, ui: { x: 2340, y: 250 } },
        ],
        edges: [
          { id: 'af1', source: 'in', source_handle: 'out', target: 'ln1', target_handle: 'in' },
          { id: 'af2', source: 'ln1', source_handle: 'out', target: 'spec', target_handle: 'in' },
          { id: 'af3', source: 'in', source_handle: 'out', target: 'add1', target_handle: 'a' },
          { id: 'af4', source: 'spec', source_handle: 'out', target: 'add1', target_handle: 'b' },
          { id: 'af5', source: 'add1', source_handle: 'out', target: 'ln2', target_handle: 'in' },
          { id: 'af6', source: 'ln2', source_handle: 'out', target: 'mlp', target_handle: 'in' },
          { id: 'af7', source: 'add1', source_handle: 'out', target: 'add2', target_handle: 'a' },
          { id: 'af8', source: 'mlp', source_handle: 'out', target: 'add2', target_handle: 'b' },
          { id: 'af9', source: 'add2', source_handle: 'out', target: 'out', target_handle: 'in' },
        ],
      },
      grid_proj: {
        domain: 'Grid',
        nodes: [
          { id: 'gin', op: 'Input', label: 'Input', params: { port: 'in' }, ui: { x: 40, y: 140 } },
          { id: 'proj', op: 'Linear', label: 'Linear Proj (64)', params: { out_dim: 64 }, ui: { x: 380, y: 140 } },
          { id: 'gout', op: 'Output', label: 'Output', params: { port: 'out' }, ui: { x: 720, y: 140 } },
        ],
        edges: [
          { id: 'gp1', source: 'gin', source_handle: 'out', target: 'proj', target_handle: 'in' },
          { id: 'gp2', source: 'proj', source_handle: 'out', target: 'gout', target_handle: 'in' },
        ],
      },
    },
  },
];

export function cloneIR(ir: ModelIR): ModelIR {
  return JSON.parse(JSON.stringify(ir)) as ModelIR;
}
