import {
  countForcingChannels,
  countStaticChannels,
  getResolutionSpec,
  type DatasetConfig,
  type DiagnosticHint,
  type EdgeSpec,
  type GraphSpec,
  type ModelIR,
  type NodeDiagnostic,
  type NodeSpec,
  type SpatialDomain,
  type TensorShapeInfo,
  type ValidationResult,
} from '../types/modelIr';

function icoNodes(level: number): number {
  const lvl = Math.max(1, Math.min(3, Math.round(level)));
  return 10 * 4 ** lvl + 2;
}

function icoEdges(level: number, multimesh: boolean): number {
  const lvl = Math.max(1, Math.min(3, Math.round(level)));
  return multimesh ? 20 * (4 ** (lvl + 1) - 1) : 60 * 4 ** lvl;
}

function inferIcoLevel(numNodes: number): number | null {
  for (const lvl of [1, 2, 3]) {
    if (icoNodes(lvl) === numNodes) return lvl;
  }
  return null;
}

function fmt(domain: SpatialDomain, dims: number[]): TensorShapeInfo {
  const label =
    domain === 'Tokens' || domain === 'Mesh'
      ? `[B, ${dims[1]}, ${dims[2]}]`
      : `[B, ${dims[1]}, ${dims[2]}, ${dims[3]}]`;
  return { domain, dims, label };
}

function inputChannels(ds: DatasetConfig): [number, number] {
  const cProg = Math.max(1, ds.variables.length);
  const cStatic = countStaticChannels(ds);
  const cForcing = countForcingChannels(ds);
  return [cProg * ds.history_steps + cStatic + cForcing, cProg];
}

function spatialSize(sh: TensorShapeInfo): number {
  return sh.domain === 'Tokens' || sh.domain === 'Mesh' ? sh.dims[1] : sh.dims[1] * sh.dims[2];
}

/** Update patch_size on all PatchEmbed & Unpatchify nodes across macro & subgraphs. */
export function applyRecommendedPatchSize(ir: ModelIR, patchSize: number): ModelIR {
  const ps = Math.max(2, Math.round(patchSize));
  const patchGraph = (g: GraphSpec): GraphSpec => ({
    ...g,
    nodes: g.nodes.map((n) =>
      n.op === 'PatchEmbed' || n.op === 'Unpatchify'
        ? { ...n, params: { ...n.params, patch_size: ps } }
        : n
    ),
  });
  const nextSub: Record<string, GraphSpec> = {};
  for (const [k, sg] of Object.entries(ir.subgraphs)) {
    nextSub[k] = patchGraph(sg);
  }
  return {
    ...ir,
    macro_graph: patchGraph(ir.macro_graph),
    subgraphs: nextSub,
  };
}

function topoSort(graph: GraphSpec, scope: string): { order: NodeSpec[]; errors: string[] } {
  const map = new Map<string, NodeSpec>();
  const indeg = new Map<string, number>();
  const adj = new Map<string, string[]>();
  const errors: string[] = [];

  for (const n of graph.nodes) {
    if (map.has(n.id)) errors.push(`[${scope}] 重複したノードID '${n.id}'`);
    map.set(n.id, n);
    indeg.set(n.id, 0);
    adj.set(n.id, []);
  }
  for (const e of graph.edges) {
    if (!map.has(e.source) || !map.has(e.target)) {
      errors.push(`[${scope}] 無効なエッジ (${e.source} -> ${e.target})`);
      continue;
    }
    adj.get(e.source)!.push(e.target);
    indeg.set(e.target, (indeg.get(e.target) ?? 0) + 1);
  }
  const q: string[] = [];
  for (const [id, d] of indeg.entries()) if (d === 0) q.push(id);
  const order: NodeSpec[] = [];
  while (q.length > 0) {
    const id = q.shift()!;
    order.push(map.get(id)!);
    for (const nxt of adj.get(id) ?? []) {
      const nd = (indeg.get(nxt) ?? 1) - 1;
      indeg.set(nxt, nd);
      if (nd === 0) q.push(nxt);
    }
  }
  if (order.length !== graph.nodes.length) {
    errors.push(`[${scope}] グラフ内に循環（サイクル）が検出されました。`);
  }
  return { order, errors };
}

function detectLnStyle(graph: GraphSpec): 'pre' | 'post' | 'mixed' | 'none' {
  const nodeMap = new Map(graph.nodes.map((n) => [n.id, n]));
  const inc = new Map<string, string[]>();
  const out = new Map<string, string[]>();
  for (const e of graph.edges) {
    inc.set(e.target, [...(inc.get(e.target) ?? []), e.source]);
    out.set(e.source, [...(out.get(e.source) ?? []), e.target]);
  }
  const normOps = new Set(['LayerNorm', 'RMSNorm', 'GroupNorm']);
  const mixerOps = new Set(['MultiHeadSelfAttention', 'CircularConv2d', 'SpectralConv2d', 'MeshGraphConv', 'MLP']);
  const addOps = new Set(['Add', 'LayerScaleAdd']);

  let preHits = 0;
  let postHits = 0;
  for (const n of graph.nodes) {
    if (!normOps.has(n.op)) continue;
    const preds = (inc.get(n.id) ?? []).map((id) => nodeMap.get(id)?.op ?? '');
    const succs = (out.get(n.id) ?? []).map((id) => nodeMap.get(id)?.op ?? '');
    const isPost =
      preds.some((p) => addOps.has(p)) &&
      (succs.includes('Output') || succs.some((s) => addOps.has(s)) || !succs.some((s) => mixerOps.has(s)));
    if (isPost) postHits++;
    else if (succs.some((s) => mixerOps.has(s))) preHits++;
  }
  if (postHits > 0 && preHits === 0) return 'post';
  if (preHits > 0 && postHits === 0) return 'pre';
  if (postHits > 0 && preHits > 0) return 'mixed';
  return 'none';
}

function inferOp(
  node: NodeSpec,
  inputs: Record<string, TensorShapeInfo>,
  ds: DatasetConfig,
  scope: string
): { outs: Record<string, TensorShapeInfo>; params: number; flops: number; errs: string[] } {
  const op = node.op;
  const p = node.params;
  const errs: string[] = [];
  const [cTotal, cProg] = inputChannels(ds);
  const resSpec = getResolutionSpec(ds.resolution);
  const latSize = resSpec.latSize;
  const lonSize = resSpec.lonSize;

  if (op === 'WeatherInput') {
    const xs = fmt('Grid', [1, latSize, lonSize, cTotal]);
    const bs = fmt('Grid', [1, latSize, lonSize, cProg]);
    return { outs: { x: xs, out: xs, prog_last: bs }, params: 0, flops: 0, errs };
  }
  if (op === 'Input') {
    const inp = inputs['in'] ?? inputs['__external__'];
    if (!inp) return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] Input の形状が不明です。`] };
    return { outs: { out: inp }, params: 0, flops: 0, errs };
  }
  if (op === 'Output') {
    const inp = inputs['in'];
    if (!inp) return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] Output が未接続です。`] };
    return { outs: { out: inp }, params: 0, flops: 0, errs };
  }
  if (op === 'ForecastHead') {
    const delta = inputs['delta'] ?? inputs['in'];
    if (!delta) return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] delta 入力が未接続です。`] };
    if (delta.domain !== 'Grid') {
      const bridge = delta.domain === 'Mesh' ? 'Mesh→Grid (MeshToGrid)' : 'Unpatchify または Tokens→Grid';
      return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] ForecastHead は Grid 入力が必要です（現在: ${delta.domain}）。手前に ${bridge} を挟んでください。`] };
    }
    const mode = String(p.mode ?? 'residual_diff_norm');
    const base = inputs['base'];
    if (mode !== 'direct' && !base) {
      errs.push(`[${scope}:${node.id}] 残差モード (${mode}) では base 入力 (in.prog_last) を接続してください。`);
    }
    let outH = delta.dims[1];
    let outW = delta.dims[2];
    if (
      base &&
      base.domain === 'Grid' &&
      Math.abs(delta.dims[1] - base.dims[1]) <= 3 &&
      Math.abs(delta.dims[2] - base.dims[2]) <= 3
    ) {
      outH = base.dims[1];
      outW = base.dims[2];
    }
    const dIn = delta.dims[3];
    return {
      outs: { out: fmt('Grid', [1, outH, outW, cProg]) },
      params: dIn * cProg + cProg,
      flops: 2 * outH * outW * dIn * cProg,
      errs,
    };
  }
  if (op === 'Add' || op === 'LayerScaleAdd' || op === 'Concat') {
    const a = inputs['a'];
    const b = inputs['b'];
    if (!a || !b) {
      errs.push(`[${scope}:${node.id}] ${op} には a / b 両方の入力が必要です。`);
      const avail = a ?? b;
      return { outs: avail ? { out: avail } : {}, params: 0, flops: 0, errs };
    }
    if (a.domain !== b.domain) {
      errs.push(`[${scope}:${node.id}] ${op} の入力ドメインが不一致です (${a.domain} vs ${b.domain})。空間変換ノード（PatchEmbed / Grid→Tokens / Grid→Mesh 等）で型を揃えてください。`);
      return { outs: {}, params: 0, flops: 0, errs };
    }
    let alignedSpatial = a.dims.slice(0, -1);
    const aSpat = a.dims.slice(0, -1).join(',');
    const bSpat = b.dims.slice(0, -1).join(',');
    if (aSpat !== bSpat) {
      if (
        a.domain === 'Grid' &&
        Math.abs(a.dims[1] - b.dims[1]) <= 3 &&
        Math.abs(a.dims[2] - b.dims[2]) <= 3
      ) {
        alignedSpatial = [a.dims[0], Math.min(a.dims[1], b.dims[1]), Math.min(a.dims[2], b.dims[2])];
      } else {
        errs.push(`[${scope}:${node.id}] 空間サイズ不一致 (${a.label} vs ${b.label})`);
        return { outs: {}, params: 0, flops: 0, errs };
      }
    }
    if (op === 'Concat') {
      return {
        outs: { out: fmt(a.domain, [...alignedSpatial, a.dims[a.dims.length - 1] + b.dims[b.dims.length - 1]]) },
        params: 0,
        flops: 0,
        errs,
      };
    }
    if (a.dims[a.dims.length - 1] !== b.dims[b.dims.length - 1]) {
      errs.push(`[${scope}:${node.id}] チャネル数不一致 (${a.dims[a.dims.length - 1]} vs ${b.dims[b.dims.length - 1]})`);
      return { outs: {}, params: 0, flops: 0, errs };
    }
    const d = a.dims[a.dims.length - 1];
    const outSh = fmt(a.domain, [...alignedSpatial, d]);
    return { outs: { out: outSh }, params: op === 'LayerScaleAdd' ? d : 0, flops: spatialSize(outSh) * d, errs };
  }

  const inp = inputs['in'];
  if (!inp) return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] ${op} の入力が未接続です。`] };
  const dIn = inp.dims[inp.dims.length - 1];

  switch (op) {
    case 'PatchEmbed': {
      if (inp.domain !== 'Grid') return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] Grid 入力が必要です。`] };
      const ps = Math.max(1, Number(p.patch_size ?? 2));
      const ed = Number(p.embed_dim ?? 128);
      const h = inp.dims[1];
      const w = inp.dims[2];
      if (ps > Math.max(h, w)) {
        return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] patch_size=${ps} が格子サイズ (${h}×${w}) を超えています。`] };
      }
      const nTok = Math.ceil(h / ps) * Math.ceil(w / ps);
      let params = ps * ps * dIn * ed + ed;
      if (String(p.pos_embed ?? 'sin2d') === 'learned') params += nTok * ed;
      return { outs: { out: fmt('Tokens', [1, nTok, ed]) }, params, flops: 2 * nTok * ps * ps * dIn * ed, errs };
    }
    case 'Unpatchify': {
      if (inp.domain !== 'Tokens') return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] Tokens 入力が必要です。`] };
      const ps = Math.max(1, Number(p.patch_size ?? 2));
      const od = Number(p.out_dim ?? 64);
      const exp = Math.ceil(latSize / ps) * Math.ceil(lonSize / ps);
      if (inp.dims[1] !== exp) return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] トークン数 ${inp.dims[1]} ≠ 期待値 ${exp}`] };
      return { outs: { out: fmt('Grid', [1, latSize, lonSize, od]) }, params: dIn * ps * ps * od + ps * ps * od, flops: 2 * exp * dIn * ps * ps * od, errs };
    }
    case 'GridToTokens': {
      if (inp.domain !== 'Grid') return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] Grid 入力が必要です（現在: ${inp.domain}）。`] };
      const h = inp.dims[1];
      const w = inp.dims[2];
      const nTok = h * w;
      const pe = String(p.pos_embed ?? 'sin2d');
      const params = pe === 'learned' ? nTok * dIn : 0;
      const flops = pe !== 'none' ? nTok * dIn : 0;
      return { outs: { out: fmt('Tokens', [1, nTok, dIn]) }, params, flops, errs };
    }
    case 'TokensToGrid': {
      if (inp.domain !== 'Tokens') return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] Tokens 入力が必要です（現在: ${inp.domain}）。`] };
      const nTok = inp.dims[1];
      const rawDiv = p.scale_div ?? 'auto';
      let targetHW: [number, number] | null = null;
      if (String(rawDiv) === 'auto') {
        for (const s of [1, 2, 4, 8, 16]) {
          const th = Math.ceil(latSize / s);
          const tw = Math.ceil(lonSize / s);
          if (th * tw === nTok) {
            targetHW = [th, tw];
            break;
          }
        }
      } else {
        const s = Math.max(1, Number(rawDiv));
        const th = Math.ceil(latSize / s);
        const tw = Math.ceil(lonSize / s);
        if (th * tw === nTok) {
          targetHW = [th, tw];
        } else {
          return {
            outs: {},
            params: 0,
            flops: 0,
            errs: [`[${scope}:${node.id}] トークン数 ${nTok} は scale_div=${s} の格子 ${th}×${tw} (${th * tw}) と不一致です。`],
          };
        }
      }
      if (!targetHW) {
        const cands = [1, 2, 4, 8].map((s) => `÷${s}=${Math.ceil(latSize / s) * Math.ceil(lonSize / s)}`).join(', ');
        return {
          outs: {},
          params: 0,
          flops: 0,
          errs: [`[${scope}:${node.id}] トークン数 ${nTok} に対応する格子サイズを自動特定できません（候補: ${cands}）。`],
        };
      }
      return { outs: { out: fmt('Grid', [1, targetHW[0], targetHW[1], dIn]) }, params: 0, flops: 0, errs };
    }
    case 'GridDownsample': {
      if (inp.domain !== 'Grid') {
        const bridge = inp.domain === 'Mesh' ? 'Mesh→Grid (MeshToGrid)' : 'Unpatchify または Tokens→Grid';
        return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] GridDownsample は Grid 入力が必要です（現在: ${inp.domain}）。手前に ${bridge} を挟んでください。`] };
      }
      const sc = Math.max(2, Number(p.scale ?? 2));
      const od = Number(p.out_dim ?? dIn);
      const h = Math.ceil(inp.dims[1] / sc);
      const w = Math.ceil(inp.dims[2] / sc);
      return { outs: { out: fmt('Grid', [1, h, w, od]) }, params: sc * sc * dIn * od + od, flops: 2 * h * w * sc * sc * dIn * od, errs };
    }
    case 'GridUpsample': {
      if (inp.domain !== 'Grid') {
        const bridge = inp.domain === 'Mesh' ? 'Mesh→Grid (MeshToGrid)' : 'Unpatchify または Tokens→Grid';
        return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] GridUpsample は Grid 入力が必要です（現在: ${inp.domain}）。手前に ${bridge} を挟んでください。`] };
      }
      const sc = Math.max(2, Number(p.scale ?? 2));
      const od = Number(p.out_dim ?? dIn);
      const h = Math.min(inp.dims[1] * sc, latSize);
      const w = Math.min(inp.dims[2] * sc, lonSize);
      return { outs: { out: fmt('Grid', [1, h, w, od]) }, params: dIn * od + od, flops: 2 * h * w * dIn * od, errs };
    }
    case 'LayerNorm':
    case 'RMSNorm':
    case 'GroupNorm': {
      if (op === 'GroupNorm') {
        const g = Math.max(1, Number(p.groups ?? 8));
        if (dIn % g !== 0) errs.push(`[${scope}:${node.id}] groups=${g} が D=${dIn} を割り切れません。`);
      }
      return { outs: { out: inp }, params: op === 'RMSNorm' ? dIn : 2 * dIn, flops: 4 * spatialSize(inp) * dIn, errs };
    }
    case 'Activation': {
      return { outs: { out: inp }, params: 0, flops: spatialSize(inp) * dIn, errs };
    }
    case 'Dropout': {
      return { outs: { out: inp }, params: 0, flops: 0, errs };
    }
    case 'MultiHeadSelfAttention': {
      if (inp.domain !== 'Tokens' && inp.domain !== 'Mesh') {
        return {
          outs: {},
          params: 0,
          flops: 0,
          errs: [`[${scope}:${node.id}] MultiHeadSelfAttention は Tokens または Mesh 入力が必要です（現在: ${inp.domain}）。手前に PatchEmbed / Grid→Tokens または Grid→Mesh を挟んでください。`],
        };
      }
      const heads = Math.max(1, Number(p.heads ?? 4));
      if (dIn % heads !== 0) errs.push(`[${scope}:${node.id}] heads=${heads} が D=${dIn} を割り切れません。`);
      const nTok = inp.dims[1];
      return { outs: { out: inp }, params: 4 * dIn * dIn + 4 * dIn, flops: 2 * nTok * 4 * dIn * dIn + 4 * nTok * nTok * dIn, errs };
    }
    case 'CircularConv2d': {
      if (inp.domain !== 'Grid') {
        const bridge = inp.domain === 'Mesh' ? 'Mesh→Grid (MeshToGrid)' : 'Unpatchify または Tokens→Grid';
        return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] CircularConv2d は Grid 入力が必要です（現在: ${inp.domain}）。手前に ${bridge} を挟んでください。`] };
      }
      const k = Math.max(1, Number(p.kernel_size ?? 3));
      const depthwise = Boolean(p.depthwise);
      const od = depthwise ? dIn : Number(p.out_dim ?? dIn);
      const params = depthwise ? k * k * dIn + dIn : k * k * dIn * od + od;
      const flops = depthwise ? 2 * inp.dims[1] * inp.dims[2] * k * k * dIn : 2 * inp.dims[1] * inp.dims[2] * k * k * dIn * od;
      return { outs: { out: fmt('Grid', [1, inp.dims[1], inp.dims[2], od]) }, params, flops, errs };
    }
    case 'SpectralConv2d': {
      if (inp.domain === 'Tokens' || inp.domain === 'Mesh') {
        const bridge = inp.domain === 'Mesh' ? 'Mesh→Grid (MeshToGrid)' : 'Unpatchify または Tokens→Grid';
        return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] SpectralConv2d は Grid 入力が必要です（現在: ${inp.domain}）。手前に ${bridge} を挟んでください。`] };
      }
      const mLat = Math.max(1, Math.round(Number(p.modes_lat ?? 12)));
      const mLon = Math.max(1, Math.round(Number(p.modes_lon ?? 20)));
      const effMl = Math.min(Math.floor((inp.dims[1] + 1) / 2), mLat);
      const effMn = Math.min(Math.floor(inp.dims[2] / 2) + 1, mLon);
      const params = 4 * mLat * mLon * dIn + 2 * dIn * dIn;
      const flops = 4 * (2 * effMl) * effMn * dIn * dIn + Math.floor(5 * inp.dims[1] * inp.dims[2] * dIn * 6);
      return { outs: { out: inp }, params, flops, errs };
    }
    case 'GridToMesh': {
      if (inp.domain !== 'Grid') {
        return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] GridToMesh は Grid 入力が必要です（現在: ${inp.domain}）。`] };
      }
      const lvl = Math.max(1, Math.min(3, Math.round(Number(p.mesh_level ?? 2))));
      const ed = Number(p.embed_dim ?? 128);
      const k = Math.max(1, Math.min(6, Math.round(Number(p.k_neighbors ?? 3))));
      const h = inp.dims[1];
      const w = inp.dims[2];
      const v = icoNodes(lvl);
      const eG2m = h * w * Math.min(k, v);
      const params = dIn * ed + 2 * ed * ed + 17 * ed;
      const flops = 2 * (h * w * dIn * ed + eG2m * ed * ed + v * ed * ed);
      return { outs: { out: fmt('Mesh', [1, v, ed]) }, params, flops, errs };
    }
    case 'MeshGraphConv': {
      if (inp.domain !== 'Mesh') {
        return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] MeshGraphConv は Mesh 入力が必要です（現在: ${inp.domain}）。手前に Grid→Mesh (GridToMesh) を挟んでください。`] };
      }
      const v = inp.dims[1];
      const lvl = inferIcoLevel(v);
      if (lvl === null) {
        return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] Mesh 頂点数 ${v} が正二十面体メッシュ（42 / 162 / 642）と一致しません。`] };
      }
      const multimesh = p.multimesh === undefined ? true : Boolean(p.multimesh);
      const e = icoEdges(lvl, multimesh);
      const params = 6 * dIn * dIn + 14 * dIn;
      const flops = 2 * (2 * v * dIn * dIn + e * dIn * dIn + 3 * v * dIn * dIn);
      return { outs: { out: inp }, params, flops, errs };
    }
    case 'MeshToGrid': {
      if (inp.domain !== 'Mesh') {
        return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] MeshToGrid は Mesh 入力が必要です（現在: ${inp.domain}）。`] };
      }
      const v = inp.dims[1];
      const lvl = inferIcoLevel(v);
      if (lvl === null) {
        return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] Mesh 頂点数 ${v} が正二十面体メッシュ（42 / 162 / 642）と一致しません。`] };
      }
      const od = Number(p.out_dim ?? (dIn >= 64 ? Math.floor(dIn / 2) : dIn));
      const k = Math.max(1, Math.min(6, Math.round(Number(p.k_neighbors ?? 3))));
      const g = latSize * lonSize;
      const params = dIn * od + od * od + 12 * od;
      const flops = 2 * (v * dIn * od + g * od * od + g * Math.min(k, v) * od);
      return { outs: { out: fmt('Grid', [1, latSize, lonSize, od]) }, params, flops, errs };
    }
    case 'MLP': {
      const ratio = Number(p.ratio ?? 4);
      const act = String(p.act ?? 'gelu');
      const hidden = Math.max(4, Math.round(dIn * ratio));
      const od = Number(p.out_dim ?? dIn);
      const params = act === 'swiglu' ? dIn * 2 * hidden + 2 * hidden + hidden * od + od : dIn * hidden + hidden + hidden * od + od;
      return { outs: { out: fmt(inp.domain, [...inp.dims.slice(0, -1), od]) }, params, flops: 2 * spatialSize(inp) * (dIn * hidden + hidden * od), errs };
    }
    case 'Linear': {
      const od = Number(p.out_dim ?? dIn);
      return { outs: { out: fmt(inp.domain, [...inp.dims.slice(0, -1), od]) }, params: dIn * od + od, flops: 2 * spatialSize(inp) * dIn * od, errs };
    }
    default:
      return { outs: {}, params: 0, flops: 0, errs: [`[${scope}:${node.id}] 未知のオペレーター: ${op}`] };
  }
}

function estimateOpActBytes(
  node: NodeSpec,
  inputs: Record<string, TensorShapeInfo>,
  outs: Record<string, TensorShapeInfo>
): number {
  const op = node.op;
  if (op === 'Input' || op === 'Output' || op === 'Subgraph' || op === 'RepeatBlock') return 0;
  const inp = inputs['in'] ?? inputs['a'];
  const out = outs['out'];
  const inElems = inp && inp.dims.length > 0 ? spatialSize(inp) * inp.dims[inp.dims.length - 1] : 0;
  const outElems = out && out.dims.length > 0 ? spatialSize(out) * out.dims[out.dims.length - 1] : 0;
  const p = node.params;

  if (op === 'MultiHeadSelfAttention' && inp && (inp.domain === 'Tokens' || inp.domain === 'Mesh')) {
    const nTok = inp.dims[1];
    const d = inp.dims[inp.dims.length - 1];
    const heads = Math.max(1, Number(p.heads ?? 4));
    return 12 * nTok * d + 6 * heads * nTok * nTok;
  }
  if (op === 'GridToMesh' && inp && out) {
    const h = inp.dims[1];
    const w = inp.dims[2];
    const d = out.dims[out.dims.length - 1];
    const k = Math.max(1, Math.min(6, Math.round(Number(p.k_neighbors ?? 3))));
    const eG2m = h * w * k;
    return 2 * (inElems + outElems + 2 * eG2m * d);
  }
  if (op === 'MeshGraphConv' && inp && inp.domain === 'Mesh') {
    const v = inp.dims[1];
    const d = inp.dims[inp.dims.length - 1];
    const lvl = inferIcoLevel(v) ?? 2;
    const multimesh = p.multimesh === undefined ? true : Boolean(p.multimesh);
    const e = icoEdges(lvl, multimesh);
    return 2 * (5 * v * d + 2 * e * d);
  }
  if (op === 'MeshToGrid' && inp && out) {
    const g = out.dims[1] * out.dims[2];
    const d = out.dims[out.dims.length - 1];
    const k = Math.max(1, Math.min(6, Math.round(Number(p.k_neighbors ?? 3))));
    return 2 * (inElems + outElems + g * k * d);
  }
  if (op === 'MLP' && inp) {
    const d = inp.dims[inp.dims.length - 1];
    const ratio = Number(p.ratio ?? 4);
    const act = String(p.act ?? 'gelu');
    const hidden = Math.max(4, Math.round(d * ratio));
    const spat = spatialSize(inp);
    const hiddenMult = act === 'swiglu' ? 3 : 2;
    return (inElems + outElems + spat * hidden * hiddenMult) * 2;
  }
  if (op === 'LayerNorm' || op === 'RMSNorm' || op === 'GroupNorm') return 4 * outElems;
  if (op === 'SpectralConv2d') return 44 * outElems;
  if (op === 'CircularConv2d') return 2 * inElems + 4 * outElems;
  if (
    op === 'PatchEmbed' ||
    op === 'Unpatchify' ||
    op === 'GridDownsample' ||
    op === 'GridUpsample' ||
    op === 'Linear' ||
    op === 'ForecastHead'
  ) {
    return 2 * (inElems + outElems);
  }
  return 2 * outElems;
}

export interface ValidateLocalOptions {
  batchSize?: number;
  maxRolloutSteps?: number;
  vramBudgetGb?: number | null;
}

export function validateLocal(ir: ModelIR, ds: DatasetConfig, opts?: ValidateLocalOptions): ValidationResult {
  const errors: string[] = [];
  const warnings: DiagnosticHint[] = [];
  const padModes = new Set<string>();
  const nodeDiags: NodeDiagnostic[] = [];
  const macroNodeShapes: Record<string, Record<string, TensorShapeInfo>> = {};
  const macroEdgeShapes: Record<string, TensorShapeInfo> = {};
  const sgNodeShapes: Record<string, Record<string, Record<string, TensorShapeInfo>>> = {};
  const sgEdgeShapes: Record<string, Record<string, TensorShapeInfo>> = {};
  const sgParams: Record<string, number> = {};
  const sgInputShapes = new Map<string, TensorShapeInfo>();
  const referencedRefs = new Set<string>();

  let totalParams = 0;
  let totalFlops = 0;
  let totalActBytes = 0;
  let headMode = 'residual_diff_norm';
  let hasGlobalSkip = false;
  const lnStyles: string[] = [];

  const { order, errors: sErrs } = topoSort(ir.macro_graph, 'macro');
  errors.push(...sErrs);
  const incoming = new Map<string, EdgeSpec[]>();
  for (const e of ir.macro_graph.edges) incoming.set(e.target, [...(incoming.get(e.target) ?? []), e]);

  if (sErrs.length === 0) {
    for (const node of order) {
      const inpMap: Record<string, TensorShapeInfo> = {};
      for (const e of incoming.get(node.id) ?? []) {
        const src = macroNodeShapes[e.source];
        const sh = src?.[e.source_handle] ?? src?.out;
        if (sh) {
          inpMap[e.target_handle] = sh;
          macroEdgeShapes[e.id] = sh;
        }
        if (e.source_handle === 'prog_last' && node.op === 'ForecastHead') hasGlobalSkip = true;
      }

      if (node.op === 'Subgraph' || node.op === 'RepeatBlock') {
        const ref = String(node.params.ref ?? '');
        referencedRefs.add(ref);
        const sg = ir.subgraphs[ref];
        if (!sg) {
          errors.push(`[macro:${node.id}] サブグラフ '${ref}' が見つかりません。`);
          macroNodeShapes[node.id] = {};
          continue;
        }
        const curInSh = inpMap['in'];
        if (curInSh) {
          const prevInSh = sgInputShapes.get(ref);
          if (
            prevInSh &&
            (prevInSh.domain !== curInSh.domain || prevInSh.dims.join(',') !== curInSh.dims.join(','))
          ) {
            errors.push(
              `[macro:${node.id}] サブグラフ '${ref}' が異なる入力形状 (${prevInSh.label} vs ${curInSh.label}) で複数回参照されています。別ブランチにする場合は新規サブグラフを作成してください。`
            );
          } else {
            sgInputShapes.set(ref, curInSh);
          }
        }
        const rep = node.op === 'RepeatBlock' ? Math.max(1, Number(node.params.repeat ?? 1)) : 1;
        const share = Boolean(node.params.share_weights ?? false);
        const subSort = topoSort(sg, ref);
        errors.push(...subSort.errors);

        const sInc = new Map<string, EdgeSpec[]>();
        for (const e of sg.edges) sInc.set(e.target, [...(sInc.get(e.target) ?? []), e]);
        const nShapes: Record<string, Record<string, TensorShapeInfo>> = {};
        const eShapes: Record<string, TensorShapeInfo> = {};
        let sp = 0;
        let sf = 0;
        let sAct = 0;
        const sgOut: Record<string, TensorShapeInfo> = {};
        const localDiags: NodeDiagnostic[] = [];

        if (subSort.errors.length === 0) {
          for (const sn of subSort.order) {
            const si: Record<string, TensorShapeInfo> = {};
            for (const e of sInc.get(sn.id) ?? []) {
              const ssrc = nShapes[e.source];
              const sh = ssrc?.[e.source_handle] ?? ssrc?.out;
              if (sh) {
                si[e.target_handle] = sh;
                eShapes[e.id] = sh;
              }
            }
            if (sn.op === 'Input') {
              const ext = inpMap[String(sn.params.port ?? 'in')] ?? inpMap['in'];
              if (ext) si['__external__'] = ext;
            }
            if (sn.op === 'CircularConv2d') padModes.add(String(sn.params.pad_mode ?? 'spherical'));
            const r = inferOp(sn, si, ds, ref);
            errors.push(...r.errs);
            nShapes[sn.id] = r.outs;
            sp += r.params;
            sf += r.flops;
            sAct += estimateOpActBytes(sn, si, r.outs);
            if (sn.op === 'Output' && r.outs.out) sgOut[String(sn.params.port ?? 'out')] = r.outs.out;
            localDiags.push({
              node_id: sn.id,
              scope: ref,
              op: sn.op,
              out_shape: r.outs.out ?? null,
              params: r.params,
              grad_norm: 0.95,
              grad_health: r.errs.length ? 'error' : 'ok',
              note: r.errs.join('; '),
            });
          }
        }
        if (node.op === 'RepeatBlock' && rep >= 2) {
          const sgInSh = inpMap['in'];
          const sgOutSh = sgOut.out;
          if (
            sgInSh &&
            sgOutSh &&
            (sgInSh.domain !== sgOutSh.domain || sgInSh.dims.join(',') !== sgOutSh.dims.join(','))
          ) {
            errors.push(
              `[macro:${node.id}] RepeatBlock (repeat=${rep}) の内部サブグラフ '${ref}' は入力形状 ${sgInSh.label} (${sgInSh.domain}) と出力形状 ${sgOutSh.label} (${sgOutSh.domain}) が一致している必要があります（2周目以降で次元不一致になるため）。`
            );
          }
        }
        sgNodeShapes[ref] = nShapes;
        sgEdgeShapes[ref] = eShapes;
        sgParams[ref] = sp;
        const effP = node.op === 'RepeatBlock' && share ? sp : sp * rep;
        totalParams += effP;
        totalFlops += sf * rep;
        totalActBytes += sAct * rep;
        macroNodeShapes[node.id] = sgOut;

        const st = detectLnStyle(sg);
        if (st !== 'none') lnStyles.push(st);
        if (st === 'post' && rep >= 3) {
          for (const d of localDiags) {
            if (['LayerNorm', 'RMSNorm', 'MultiHeadSelfAttention', 'CircularConv2d', 'MeshGraphConv'].includes(d.op)) {
              d.grad_norm = Number((2.1 + 0.25 * rep).toFixed(2));
              d.grad_health = 'warn';
            }
          }
        }
        nodeDiags.push(...localDiags);
      } else {
        if (node.op === 'ForecastHead') {
          headMode = String(node.params.mode ?? 'residual_diff_norm');
          if (inpMap.base) hasGlobalSkip = true;
        }
        if (node.op === 'CircularConv2d') padModes.add(String(node.params.pad_mode ?? 'spherical'));
        const r = inferOp(node, inpMap, ds, 'macro');
        errors.push(...r.errs);
        macroNodeShapes[node.id] = r.outs;
        totalParams += r.params;
        totalFlops += r.flops;
        totalActBytes += estimateOpActBytes(node, inpMap, r.outs);
        nodeDiags.push({
          node_id: node.id,
          scope: 'macro',
          op: node.op,
          out_shape: r.outs.out ?? (Object.values(r.outs)[0] ?? null),
          params: r.params,
          grad_norm: 1.0,
          grad_health: r.errs.length ? 'error' : 'ok',
          note: r.errs.join('; '),
        });
      }
    }
  }

  let lnStyle: 'pre' | 'post' | 'mixed' | 'none' = 'none';
  if (lnStyles.length > 0) {
    if (lnStyles.every((s) => s === 'pre')) lnStyle = 'pre';
    else if (lnStyles.every((s) => s === 'post')) lnStyle = 'post';
    else lnStyle = 'mixed';
  }

  if (lnStyle === 'post') {
    warnings.push({
      severity: 'warn',
      code: 'POST_LN_STABILITY',
      title: 'Post-LN 構成を検出',
      message: 'LayerNorm が残差 Add の後ろにあるため初期勾配が不安定になりやすい構成です。Pre-LN に戻すと安定します。',
      scope: 'subgraph',
    });
  } else if (lnStyle === 'pre') {
    warnings.push({
      severity: 'ok',
      code: 'PRE_LN_OK',
      title: 'Pre-LN（安定構成）',
      message: '残差経路がクリアに保たれており、深層化しても勾配が安定して伝播します。',
      scope: 'subgraph',
    });
  }
  if (headMode === 'direct' || !hasGlobalSkip) {
    warnings.push({
      severity: 'warn',
      code: 'DIRECT_HEAD',
      title: '大域残差スキップなし（直接予測）',
      message: 'in.prog_last -> head.base を接続して residual_diff_norm にすると、差分のみを学ぶため精度が大幅向上します。',
      scope: 'macro',
    });
  }
  if (padModes.has('zero')) {
    warnings.push({
      severity: 'warn',
      code: 'ZERO_PAD_SEAM',
      title: 'Zero Padding による経度 0°/360° の継ぎ目リスク',
      message: '日付変更線付近に人工的な境界ノイズが発生します。spherical / cylindrical への変更を推奨します。',
      scope: 'subgraph',
    });
  }
  if (ds.variables.length === 1 && ds.variables[0] === 'Z500') {
    if (ds.history_steps === 1) {
      warnings.push({
        severity: 'info',
        code: 'Z500_HISTORY1',
        title: 'Z500 単体 × 1時刻入力',
        message: '風速場 (U/V) がない状態で 1 時刻のみ入力すると、トラフの移動速度を推定しづらくなります。History Steps = 2 にするか T850 / U500 / V500 の追加を試してみてください。',
        scope: 'dataset',
      });
    } else {
      warnings.push({
        severity: 'info',
        code: 'Z500_ONLY_LIMIT',
        title: 'Z500 単体の物理的上限',
        message: '順圧ロスビー波の東進を学ぶ入門設定として最適です。T850 や U/V500 を加えると傾圧不安定（低気圧発達）を捉えられるようになり、2〜5日先の精度が伸びます。',
        scope: 'dataset',
      });
    }
  }

  // Resolution & ViT patch_size / odd-latitude diagnostics
  const resSpec = getResolutionSpec(ds.resolution);
  const latSize = resSpec.latSize;
  const lonSize = resSpec.lonSize;
  const recPs = resSpec.recommendedPatchSize;
  const recTok = Math.ceil(latSize / recPs) * Math.ceil(lonSize / recPs);

  const scopedNodes: Array<{ scope: string; node: NodeSpec; shapes: Record<string, TensorShapeInfo> }> = [
    ...ir.macro_graph.nodes.map((node) => ({ scope: 'macro', node, shapes: macroNodeShapes[node.id] ?? {} })),
  ];
  for (const [sgRef, sg] of Object.entries(ir.subgraphs)) {
    if (!referencedRefs.has(sgRef)) continue;
    for (const node of sg.nodes) {
      scopedNodes.push({ scope: sgRef, node, shapes: sgNodeShapes[sgRef]?.[node.id] ?? {} });
    }
  }

  let oddPadTriggered = false;
  let vitWarnEmitted = false;
  for (const { scope, node, shapes } of scopedNodes) {
    if (node.op === 'PatchEmbed') {
      const ps = Math.max(1, Number(node.params.patch_size ?? 2));
      const outSh = shapes.out;
      const nTok =
        outSh && outSh.domain === 'Tokens'
          ? outSh.dims[1]
          : Math.ceil(latSize / ps) * Math.ceil(lonSize / ps);
      if (latSize % ps !== 0 || lonSize % ps !== 0) oddPadTriggered = true;
      if (!vitWarnEmitted) {
        if (nTok >= 2048) {
          warnings.push({
            severity: 'warn',
            code: 'VIT_TOKEN_EXPLOSION',
            title: `ViT トークン数が過大です (${nTok.toLocaleString()} tokens)`,
            message: `${lonSize}×${latSize} 格子で patch_size=${ps} を使うとトークン数が ${nTok.toLocaleString()} になり、Self-Attention (O(N²)) の計算量・VRAM が急増します。patch_size=${recPs}（約 ${recTok.toLocaleString()} tokens）への変更を強く推奨します。`,
            scope,
            node_id: node.id,
          });
          vitWarnEmitted = true;
        } else if (nTok > 1024 && ps < recPs) {
          warnings.push({
            severity: 'warn',
            code: 'VIT_PATCH_RECOMMEND',
            title: `ViT は patch_size=${recPs} を推奨 (${nTok.toLocaleString()} tokens)`,
            message: `${lonSize}×${latSize} 格子で patch_size=${ps} を使うと ${nTok.toLocaleString()} tokens になります。patch_size=${recPs}（${recTok.toLocaleString()} tokens）にすると精度と速度のバランスが良好です。`,
            scope,
            node_id: node.id,
          });
          vitWarnEmitted = true;
        }
      }
    } else if (node.op === 'GridToTokens') {
      const outSh = shapes.out;
      const nTok = outSh && outSh.domain === 'Tokens' ? outSh.dims[1] : latSize * lonSize;
      if (!vitWarnEmitted && nTok >= 2048) {
        warnings.push({
          severity: 'warn',
          code: 'VIT_TOKEN_EXPLOSION',
          title: `GridToTokens のトークン数が過大です (${nTok.toLocaleString()} tokens)`,
          message: `GridToTokens が ${nTok.toLocaleString()} tokens を出力しています。後段に MultiHeadSelfAttention がある場合は O(N²) の計算量・VRAM が急増するため、手前に GridDownsample を挟むことを推奨します。`,
          scope,
          node_id: node.id,
        });
        vitWarnEmitted = true;
      }
    } else if (node.op === 'GridToMesh') {
      const lvl = Math.max(1, Math.min(3, Math.round(Number(node.params.mesh_level ?? 2))));
      if (latSize >= 120 && lvl < 3) {
        warnings.push({
          severity: 'info',
          code: 'GNN_MESH_LEVEL_RECOMMEND',
          title: '高解像度では正二十面体 Level 3 (642頂点) もおすすめ',
          message: `${lonSize}×${latSize} 格子に対して現在 mesh_level=${lvl}（${icoNodes(lvl)} 頂点）です。このまま高速に学習できますが、細かい総観スケールを表現したい場合は Level 3（642 頂点）へ上げることも検討してください。`,
          scope,
          node_id: node.id,
        });
      }
    } else if (node.op === 'GridDownsample') {
      const sc = Math.max(2, Number(node.params.scale ?? 2));
      if (latSize % sc !== 0 || lonSize % sc !== 0) oddPadTriggered = true;
    }
  }

  if (oddPadTriggered && latSize % 2 !== 0) {
    warnings.push({
      severity: 'info',
      code: 'ODD_GRID_AUTOPAD',
      title: `奇数緯度 (${latSize}) の自動パディング有効`,
      message: `${lonSize}×${latSize} (${resSpec.deg}°) 格子の奇数緯度 ${latSize} 点を PatchEmbed / GridDownsample で自動パディングし、Unpatchify / GridUpsample / Head で元の ${latSize}×${lonSize} に自動復元します。`,
      scope: 'macro',
    });
  }

  const effBs = Math.max(1, Math.min(512, Math.round(opts?.batchSize ?? 32)));
  const effKMax = Math.max(1, Math.min(24, Math.round(opts?.maxRolloutSteps ?? 1)));
  const budgetDetected = opts?.vramBudgetGb != null && opts.vramBudgetGb > 0;
  const budgetGb = budgetDetected ? Number(opts!.vramBudgetGb!.toFixed(2)) : 15.0;
  const budgetLabel = budgetDetected ? `実機 VRAM ${budgetGb.toFixed(1)} GB` : `Colab T4 相当 ${budgetGb.toFixed(1)} GB 目安`;

  const paramMb = (totalParams * 16) / 1024 ** 2;
  const baseMb = paramMb + 320;
  const actPerSampleMb = (totalActBytes / 1024 ** 2) * 1.15;
  const estVram = Number(Math.max(0.4, (baseMb + actPerSampleMb * effBs) / 1024).toFixed(2));
  const estRolloutVram = Number(Math.max(estVram, (baseMb + actPerSampleMb * effBs * effKMax) / 1024).toFixed(2));
  const estRolloutMinVram = Number(Math.max(0.4, (baseMb + actPerSampleMb * 1 * effKMax) / 1024).toFixed(2));

  const warnThresholdGb = budgetGb * 0.85;
  const hardThresholdGb = budgetGb * 0.92;

  if (estRolloutMinVram >= hardThresholdGb) {
    const stepDesc = effKMax > 1 ? `${effKMax}-step Rollout は` : '1-step 学習でも';
    warnings.push({
      severity: 'error',
      code: 'VRAM_ROLLOUT_IMPOSSIBLE',
      title: `VRAM 限界超過: ${stepDesc} batch_size=1 でも完走できない見込み`,
      message: `最小の batch_size=1 でも推定約 ${estRolloutMinVram.toFixed(1)} GB を要するため、${budgetLabel} では自動バッチ縮小でも OOM になり完走できない可能性が高いです。${effKMax > 1 ? 'Rollout ステップ数を減らすか、' : ''}GridDownsample / PatchEmbed・層数/heads 削減でモデルを軽量化してください。`,
      scope: 'macro',
    });
  } else if (estVram >= warnThresholdGb) {
    warnings.push({
      severity: 'warn',
      code: 'HIGH_VRAM_RISK',
      title: `VRAM 消費が非常に大きい構成です (推定 ${estVram.toFixed(1)} / ${budgetGb.toFixed(1)} GB · B=${effBs})`,
      message: `1-step・batch_size=${effBs} 時点で推定 ${estVram.toFixed(1)} GB を消費します（${budgetLabel}）。batch_size を下げるか、GridDownsample / PatchEmbed でトークン数を減らすことを推奨します（学習時は OOM 検知で自動バッチ縮小が働きます / B=1 最小目安: 約 ${estRolloutMinVram.toFixed(1)} GB）。`,
      scope: 'macro',
    });
  } else if (effKMax > 1 && estRolloutVram >= warnThresholdGb) {
    warnings.push({
      severity: 'warn',
      code: 'ROLLOUT_VRAM_CAUTION',
      title: `${effKMax}-step Rollout 時に VRAM 上限を超過する見込み (約 ${estRolloutVram.toFixed(1)} / ${budgetGb.toFixed(1)} GB)`,
      message: `1-step (約 ${estVram.toFixed(1)} GB) は収まりますが、最大 ${effKMax}-step Rollout ステージでは batch_size=${effBs} のままでは OOM になりやすく自動バッチ縮小が働く見込みです（batch_size=1 時は約 ${estRolloutMinVram.toFixed(1)} GB のため完走は可能な見込み）。`,
      scope: 'macro',
    });
  }
  const years = Math.max(1, ds.train_end_year - ds.start_year + 1);
  const samples = years * 365 * (24 / ds.step_hours);
  const estEta = Number(Math.max(1.5, (samples * Math.max(1, totalFlops) * 3) / 18e12 + 1.2).toFixed(1));

  return {
    valid: errors.length === 0,
    errors,
    warnings,
    total_params: totalParams,
    flops_per_sample: totalFlops,
    estimated_vram_gb: estVram,
    estimated_vram_batch_size: effBs,
    estimated_rollout_vram_gb: estRolloutVram,
    estimated_rollout_min_vram_gb: estRolloutMinVram,
    estimated_max_rollout_steps: effKMax,
    vram_budget_gb: budgetGb,
    vram_budget_detected: budgetDetected,
    estimated_t4_epoch_sec: estEta,
    ln_style: lnStyle,
    head_mode: headMode,
    pad_modes: Array.from(padModes).sort(),
    has_global_skip: hasGlobalSkip,
    macro_node_shapes: macroNodeShapes,
    macro_edge_shapes: macroEdgeShapes,
    subgraph_node_shapes: sgNodeShapes,
    subgraph_edge_shapes: sgEdgeShapes,
    node_diagnostics: nodeDiags,
    subgraph_params: sgParams,
  };
}

/** Deterministic layered left-to-right auto-layout keeping residual spines clean. */
export function autoLayoutGraph(graph: GraphSpec): GraphSpec {
  const { order } = topoSort(graph, 'layout');
  const nodesToPlace = order.length === graph.nodes.length ? order : graph.nodes;
  const inc = new Map<string, string[]>();
  for (const e of graph.edges) {
    inc.set(e.target, [...(inc.get(e.target) ?? []), e.source]);
  }
  const hasResidualAdds = nodesToPlace.some((n) => n.op === 'Add' || n.op === 'LayerScaleAdd');
  const isMacro = nodesToPlace.some((n) => n.op === 'WeatherInput' || n.op === 'ForecastHead');
  const spineOps = new Set(['Input', 'Add', 'LayerScaleAdd', 'Output']);

  const depth = new Map<string, number>();
  for (const n of nodesToPlace) {
    const preds = inc.get(n.id) ?? [];
    const d = preds.length ? Math.max(...preds.map((p) => (depth.get(p) ?? 0) + 1)) : 0;
    depth.set(n.id, d);
  }
  const byCol = new Map<number, NodeSpec[]>();
  for (const n of nodesToPlace) {
    const d = depth.get(n.id) ?? 0;
    byCol.set(d, [...(byCol.get(d) ?? []), n]);
  }
  const posMap = new Map<string, { x: number; y: number }>();
  for (const [col, list] of byCol.entries()) {
    list.forEach((n, idx) => {
      const x = 40 + col * 345;
      if (isMacro) {
        const y =
          list.length > 1
            ? 40 + idx * 165
            : n.op === 'WeatherInput' || n.op === 'ForecastHead'
              ? 175
              : 55;
        posMap.set(n.id, { x, y });
      } else if (hasResidualAdds) {
        const isSpine = spineOps.has(n.op);
        const y = isSpine ? 250 : 70;
        posMap.set(n.id, { x, y: list.length > 1 ? y + (isSpine ? 0 : -idx * 10) : y });
      } else {
        const yOffset = (idx - (list.length - 1) / 2) * 145;
        posMap.set(n.id, { x, y: 150 + yOffset });
      }
    });
  }
  return {
    ...graph,
    nodes: graph.nodes.map((n) => ({
      ...n,
      ui: posMap.get(n.id) ?? n.ui,
    })),
  };
}

/** Toggle a subgraph between Pre-LN and Post-LN automatically for fast experimentation. */
export function togglePrePostLN(graph: GraphSpec): { graph: GraphSpec; switchedTo: 'pre' | 'post' | null } {
  const style = detectLnStyle(graph);
  const normOps = new Set(['LayerNorm', 'RMSNorm', 'GroupNorm']);
  const mixerOps = new Set(['MultiHeadSelfAttention', 'CircularConv2d', 'SpectralConv2d', 'MeshGraphConv', 'MLP']);
  const nodeMap = new Map(graph.nodes.map((n) => [n.id, n]));

  // Find simple patterns (x -> ln -> mixer -> add(a:x, b:mixer) -> y)
  const edges = graph.edges.map((e) => ({ ...e }));
  let changed = false;

  if (style === 'pre' || style === 'mixed' || style === 'none') {
    // Convert Pre-LN -> Post-LN: move norm after Add
    const norms = graph.nodes.filter((n) => normOps.has(n.op));
    for (const ln of norms) {
      const inE = edges.find((e) => e.target === ln.id);
      const outE = edges.find((e) => e.source === ln.id);
      if (!inE || !outE) continue;
      const mixer = nodeMap.get(outE.target);
      if (!mixer || !mixerOps.has(mixer.op)) continue;
      const mixOut = edges.find((e) => e.source === mixer.id);
      if (!mixOut) continue;
      const addNode = nodeMap.get(mixOut.target);
      if (!addNode || !['Add', 'LayerScaleAdd'].includes(addNode.op)) continue;
      const addOutEdges = edges.filter((e) => e.source === addNode.id);

      // Rewire: inE.source -> mixer; add -> ln -> original add targets
      outE.source = inE.source;
      outE.source_handle = inE.source_handle;
      for (const ae of addOutEdges) {
        ae.source = ln.id;
        ae.source_handle = 'out';
      }
      inE.source = addNode.id;
      inE.source_handle = 'out';
      changed = true;
    }
    if (changed) {
      return { graph: autoLayoutGraph({ ...graph, edges }), switchedTo: 'post' };
    }
  } else {
    // Convert Post-LN -> Pre-LN: move norm before mixer
    const norms = graph.nodes.filter((n) => normOps.has(n.op));
    for (const ln of norms) {
      const inE = edges.find((e) => e.target === ln.id);
      const outEdges = edges.filter((e) => e.source === ln.id);
      if (!inE || outEdges.length === 0) continue;
      const addNode = nodeMap.get(inE.source);
      if (!addNode || !['Add', 'LayerScaleAdd'].includes(addNode.op)) continue;
      const bEdge = edges.find((e) => e.target === addNode.id && e.target_handle === 'b');
      const aEdge = edges.find((e) => e.target === addNode.id && e.target_handle === 'a');
      if (!bEdge || !aEdge) continue;
      const mixer = nodeMap.get(bEdge.source);
      if (!mixer || !mixerOps.has(mixer.op)) continue;
      const mixIn = edges.find((e) => e.target === mixer.id);
      if (!mixIn) continue;

      // Rewire: add targets take directly from add; aEdge.source -> ln -> mixer
      for (const oe of outEdges) {
        oe.source = addNode.id;
        oe.source_handle = 'out';
      }
      inE.source = aEdge.source;
      inE.source_handle = aEdge.source_handle;
      mixIn.source = ln.id;
      mixIn.source_handle = 'out';
      // Ensure one edge goes ln -> mixer (reuse an edge if needed)
      changed = true;
    }
    if (changed) {
      return { graph: autoLayoutGraph({ ...graph, edges }), switchedTo: 'pre' };
    }
  }
  return { graph, switchedTo: null };
}
