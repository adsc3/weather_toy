import type { ModelIR } from '../types/modelIr';
import { BUILTIN_PRESETS, cloneIR } from './presets';

export type ModelSkeletonKind = 'minimal_grid' | 'grid_cnn' | 'token_vit' | 'mesh_gnn' | 'spectral_afno' | 'clone_current';

export interface NewModelOptions {
  name: string;
  description: string;
  skeleton: ModelSkeletonKind;
  dim: number;
  repeat: number;
  headMode: 'residual' | 'direct';
  currentIR?: ModelIR;
}

function adaptPresetSkeleton(
  preset: ModelIR,
  cleanName: string,
  desc: string,
  dim: number,
  repeat: number,
  headMode: 'residual' | 'direct'
): ModelIR {
  const base = cloneIR(preset);
  base.name = cleanName;
  base.description = desc;
  const resolvedHeadMode = headMode === 'residual' ? 'residual_diff_norm' : 'direct';
  for (const n of base.macro_graph.nodes) {
    if (n.op === 'RepeatBlock') n.params.repeat = repeat;
    if (n.op === 'ForecastHead') n.params.mode = resolvedHeadMode;
  }
  if (resolvedHeadMode === 'direct') {
    base.macro_graph.edges = base.macro_graph.edges.filter((e) => e.target_handle !== 'base');
  }
  const containerOrIoOps = new Set(['WeatherInput', 'ForecastHead', 'Subgraph', 'RepeatBlock']);
  for (const n of base.macro_graph.nodes) {
    if (containerOrIoOps.has(n.op)) continue;
    if ('dim' in n.params) n.params.dim = dim;
    if ('embed_dim' in n.params) n.params.embed_dim = dim;
    if ('out_dim' in n.params) n.params.out_dim = dim;
    if ('hidden_dim' in n.params) n.params.hidden_dim = dim;
  }
  for (const sg of Object.values(base.subgraphs)) {
    for (const n of sg.nodes) {
      if ('dim' in n.params) n.params.dim = dim;
      if ('embed_dim' in n.params) n.params.embed_dim = dim;
      if ('out_dim' in n.params) n.params.out_dim = dim;
      if ('hidden_dim' in n.params) n.params.hidden_dim = dim;
    }
  }
  return base;
}

export function buildModelFromWizard(opts: NewModelOptions): ModelIR {
  const cleanName = opts.name.trim() || 'my-weather-model';
  const desc = opts.description.trim() || 'カスタム構成の 64×32 全球気象モデル';
  const dim = Math.max(16, Math.min(512, Math.round(opts.dim / 8) * 8 || 64));
  const repeat = Math.max(1, Math.min(12, Math.round(opts.repeat)));

  if (opts.skeleton === 'clone_current' && opts.currentIR) {
    const cloned = cloneIR(opts.currentIR);
    cloned.name = cleanName;
    cloned.description = desc;
    return cloned;
  }

  if (opts.skeleton === 'grid_cnn') {
    const preset = BUILTIN_PRESETS.find((p) => p.name.toLowerCase().includes('unet')) ?? BUILTIN_PRESETS[0];
    return adaptPresetSkeleton(preset, cleanName, desc, dim, repeat, opts.headMode);
  }

  if (opts.skeleton === 'token_vit') {
    const preset = BUILTIN_PRESETS.find((p) => p.name.toLowerCase().includes('vit')) ?? BUILTIN_PRESETS[1];
    return adaptPresetSkeleton(preset, cleanName, desc, dim, repeat, opts.headMode);
  }

  if (opts.skeleton === 'mesh_gnn') {
    const preset = BUILTIN_PRESETS.find((p) => p.name.toLowerCase().includes('gnn')) ?? BUILTIN_PRESETS[2];
    return adaptPresetSkeleton(preset, cleanName, desc, dim, repeat, opts.headMode);
  }

  if (opts.skeleton === 'spectral_afno') {
    const preset = BUILTIN_PRESETS.find((p) => p.name.toLowerCase().includes('afno')) ?? BUILTIN_PRESETS[3];
    return adaptPresetSkeleton(preset, cleanName, desc, dim, repeat, opts.headMode);
  }

  // Minimal Grid EPD skeleton (clean starting point for building a custom Processor from scratch)
  return {
    schema_version: '0.1',
    name: cleanName,
    description: desc,
    macro_graph: {
      domain: 'Grid',
      nodes: [
        { id: 'in_weather', op: 'WeatherInput', label: 'WeatherInput', params: {}, ui: { x: 40, y: 80 } },
        { id: 'enc', op: 'Subgraph', label: 'Encoder: LinearProj', params: { ref: 'encoder_proj' }, ui: { x: 360, y: 80 } },
        { id: 'proc', op: 'RepeatBlock', label: `Processor ×${repeat}`, params: { ref: 'custom_block', repeat, share_weights: false }, ui: { x: 700, y: 80 } },
        { id: 'dec', op: 'Subgraph', label: 'Decoder: HeadProj', params: { ref: 'decoder_proj' }, ui: { x: 1040, y: 80 } },
        { id: 'head', op: 'ForecastHead', label: 'ForecastHead', params: { mode: opts.headMode === 'residual' ? 'residual_diff_norm' : 'direct' }, ui: { x: 1380, y: 80 } },
      ],
      edges: [
        { id: 'm1', source: 'in_weather', source_handle: 'x', target: 'enc', target_handle: 'in' },
        { id: 'm2', source: 'enc', source_handle: 'out', target: 'proc', target_handle: 'in' },
        { id: 'm3', source: 'proc', source_handle: 'out', target: 'dec', target_handle: 'in' },
        { id: 'm4', source: 'dec', source_handle: 'out', target: 'head', target_handle: 'delta' },
        ...(opts.headMode === 'residual'
          ? [{ id: 'm_skip', source: 'in_weather', source_handle: 'prog_last', target: 'head', target_handle: 'base' }]
          : []),
      ],
    },
    subgraphs: {
      encoder_proj: {
        domain: 'Grid',
        nodes: [
          { id: 'in', op: 'Input', label: 'Input', params: {}, ui: { x: 40, y: 120 } },
          { id: 'conv_in', op: 'CircularConv2d', label: 'Stem Conv', params: { out_dim: dim, kernel_size: 3, pad_mode: 'spherical' }, ui: { x: 340, y: 120 } },
          { id: 'out', op: 'Output', label: 'Output', params: {}, ui: { x: 640, y: 120 } },
        ],
        edges: [
          { id: 'e1', source: 'in', source_handle: 'out', target: 'conv_in', target_handle: 'in' },
          { id: 'e2', source: 'conv_in', source_handle: 'out', target: 'out', target_handle: 'in' },
        ],
      },
      custom_block: {
        domain: 'Grid',
        nodes: [
          { id: 'in', op: 'Input', label: 'Input', params: {}, ui: { x: 40, y: 120 } },
          { id: 'norm1', op: 'LayerNorm', label: 'LayerNorm', params: { eps: 1e-5 }, ui: { x: 310, y: 40 } },
          { id: 'conv1', op: 'CircularConv2d', label: 'Spherical Conv', params: { out_dim: dim, kernel_size: 3, pad_mode: 'spherical' }, ui: { x: 600, y: 40 } },
          { id: 'add1', op: 'Add', label: 'Residual Add', params: {}, ui: { x: 900, y: 120 } },
          { id: 'out', op: 'Output', label: 'Output', params: {}, ui: { x: 1180, y: 120 } },
        ],
        edges: [
          { id: 'c1', source: 'in', source_handle: 'out', target: 'norm1', target_handle: 'in' },
          { id: 'c2', source: 'norm1', source_handle: 'out', target: 'conv1', target_handle: 'in' },
          { id: 'c3', source: 'in', source_handle: 'out', target: 'add1', target_handle: 'a' },
          { id: 'c4', source: 'conv1', source_handle: 'out', target: 'add1', target_handle: 'b' },
          { id: 'c5', source: 'add1', source_handle: 'out', target: 'out', target_handle: 'in' },
        ],
      },
      decoder_proj: {
        domain: 'Grid',
        nodes: [
          { id: 'in', op: 'Input', label: 'Input', params: {}, ui: { x: 40, y: 120 } },
          { id: 'norm_out', op: 'LayerNorm', label: 'Final Norm', params: { eps: 1e-5 }, ui: { x: 340, y: 120 } },
          { id: 'proj_out', op: 'CircularConv2d', label: 'Out Proj', params: { out_dim: dim, kernel_size: 1, pad_mode: 'spherical' }, ui: { x: 640, y: 120 } },
          { id: 'out', op: 'Output', label: 'Output', params: {}, ui: { x: 940, y: 120 } },
        ],
        edges: [
          { id: 'd1', source: 'in', source_handle: 'out', target: 'norm_out', target_handle: 'in' },
          { id: 'd2', source: 'norm_out', source_handle: 'out', target: 'proj_out', target_handle: 'in' },
          { id: 'd3', source: 'proj_out', source_handle: 'out', target: 'out', target_handle: 'in' },
        ],
      },
    },
  };
}
