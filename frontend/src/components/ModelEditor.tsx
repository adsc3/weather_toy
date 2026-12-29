import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Controls,
  MarkerType,
  MiniMap,
  NodeChangeset,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type Connection,
  type Edge,
  type Node,
  type OnEdgesChange,
  type OnNodeDrag,
  type OnNodesChange,
} from '@xyflow/react';
import {
  ArrowLeft,
  ArrowLeftRight,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  CopyPlus,
  Download,
  FileJson,
  FlaskConical,
  Folder,
  FolderOpen,
  HelpCircle,
  LayoutGrid,
  Plus,
  Redo2,
  Save,
  Search,
  Sparkles,
  Trash2,
  Undo2,
  UnfoldHorizontal,
  Upload,
  X,
} from 'lucide-react';
import { codegenRemote, dryRunRemote } from '../api/client';
import { buildFallbackPyTorchCode } from '../engine/codegen';
import { applyRecommendedPatchSize, autoLayoutGraph, togglePrePostLN } from '../engine/graphValidator';
import { buildModelFromWizard, type ModelSkeletonKind } from '../engine/modelTemplates';
import { DOMAIN_EDGE_COLOR, getOpDomains, NODE_CATALOG, opAcceptsDomain, PALETTE_CATEGORIES } from '../engine/nodeCatalog';
import { cloneIR } from '../engine/presets';
import {
  getResolutionSpec,
  type DatasetConfig,
  type DryRunResult,
  type EdgeSpec,
  type GraphSpec,
  type HealthInfo,
  type ModelIR,
  type NodeSpec,
  type SavedModelRecord,
  type ValidationResult,
} from '../types/modelIr';
import { FlowNode, type AtmosFlowNodeData } from './FlowNode';
import { TermTip } from './HelpTip';

const PARAM_TIPS: Record<string, { title: string; tip: string }> = {
  patch_size: {
    title: 'Patch Size (パッチ分割サイズ)',
    tip: '格子を p×p のパッチに束ねてトークン化します。高解像度（128×64→4、240×121→8）で適切に大きくすると Self-Attention の O(N²) 爆発を防げます。',
  },
  pad_mode: {
    title: '境界パディング方式',
    tip: '経度 0°/360° の境界処理。circular / spherical は東端と西端を連続接続して日付変更線の継ぎ目ノイズを防ぎます。zero は人工的な境界誤差が出やすい設定です。',
  },
  padding: {
    title: '境界パディング方式',
    tip: '経度 0°/360° の境界処理。circular / spherical は地球の周期性を保ちます。zero は日付変更線付近に継ぎ目ノイズが生じやすくなります。',
  },
  heads: {
    title: 'Attention ヘッド数',
    tip: 'Multi-Head Self-Attention の並列ヘッド数。隠れ次元 D を割り切れる値（例: D=128 なら 4 や 8）を指定します。',
  },
  modes: {
    title: 'Fourier 保持モード数',
    tip: 'SpectralConv2d で重みを掛ける低〜中波数フーリエモードの上限数。大きいほど細かい空間構造を表現できますがパラメータ数も増えます。',
  },
  init_scale: {
    title: 'LayerScale 初期値',
    tip: '残差ブランチ出力に掛ける学習可能スカラー γ の初期値（例: 0.1）。小さく始めると深いネットワークでも学習初期の勾配爆発を防げます。',
  },
  mode: {
    title: '予測ヘッド方式 (ForecastHead)',
    tip: 'residual_diff_norm（推奨）は 1 ステップの変化量 Δx のみを学習して現在値に足し戻す方式。direct は次時刻の絶対値を直接予測します。',
  },
  repeat: {
    title: '繰り返し層数 (Repeat)',
    tip: 'このサブグラフ（Processor ブロック）を何層積み重ねるかを指定します。増やすと表現力は上がりますが計算時間と VRAM も比例して増えます。',
  },
  dim: {
    title: '埋め込み / 隠れ次元 D',
    tip: '特徴表現のチャンネル幅 D。大きいほど表現力が上がりますがパラメータ数はおよそ D² に比例します。',
  },
  hidden_dim: {
    title: 'MLP 中間次元',
    tip: 'Feed-Forward / MLP 層の中間幅（通常は隠れ次元 D の 2〜4 倍）。',
  },
  kernel_size: {
    title: '畳み込みカーネルサイズ',
    tip: '局所的な空間受容野の大きさ（通常 3×3）。大きくすると広域を一度に見ますが計算量が増えます。',
  },
  scale: {
    title: '空間解像度スケール倍率',
    tip: 'GridDownsample / GridUpsample で縦横の格子点数を何分の 1（何倍）にするか。奇数緯度（121）でも自動でパディング・復元されます。',
  },
};

const NODE_TYPES = { atmosNode: FlowNode };
const FIT_VIEW_OPTIONS = { padding: 0.14 };
const DELETE_KEY_CODE = ['Backspace', 'Delete'];
const FLOW_STYLE = { background: '#eef2f6' };
const MINIMAP_STYLE = { width: 130, height: 80, border: '1px solid #dce3ea', borderRadius: 6 };

function fmtParams(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)} M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} K`;
  return `${n}`;
}

function sameNodeData(a: AtmosFlowNodeData, b: AtmosFlowNodeData): boolean {
  if (
    a.nodeId !== b.nodeId ||
    a.op !== b.op ||
    a.label !== b.label ||
    a.inDomain !== b.inDomain ||
    a.outShapeLabel !== b.outShapeLabel ||
    a.outDomain !== b.outDomain ||
    a.paramCount !== b.paramCount ||
    a.gradNorm !== b.gradNorm ||
    a.gradHealth !== b.gradHealth ||
    a.isContainer !== b.isContainer ||
    a.onDrillDown !== b.onDrillDown
  ) {
    return false;
  }
  const ak = Object.keys(a.params);
  const bk = Object.keys(b.params);
  if (ak.length !== bk.length) return false;
  for (const k of ak) {
    if (a.params[k] !== b.params[k]) return false;
  }
  return true;
}

const PROTECTED_IO_OPS = new Set(['WeatherInput', 'ForecastHead', 'Input', 'Output']);

function buildRfNodeData(
  n: NodeSpec,
  scope: string,
  nodeShapes: Record<string, Record<string, { label: string; domain: AtmosFlowNodeData['outDomain'] }>>,
  edges: EdgeSpec[],
  edgeShapes: Record<string, { label?: string; domain?: AtmosFlowNodeData['outDomain'] }>,
  validation: ValidationResult,
  onDrillDown: (targetRef: string) => void
): AtmosFlowNodeData {
  const shMap = nodeShapes[n.id] ?? {};
  const outSh = shMap.out ?? shMap.x ?? Object.values(shMap)[0];
  let inDomain: AtmosFlowNodeData['inDomain'] = undefined;
  for (const e of edges) {
    if (e.target === n.id) {
      const dom = edgeShapes[e.id]?.domain;
      if (dom) {
        inDomain = dom;
        break;
      }
    }
  }
  const diag = validation.node_diagnostics.find((d) => d.scope === scope && d.node_id === n.id);
  const isContainer = n.op === 'Subgraph' || n.op === 'RepeatBlock';
  const ref = typeof n.params.ref === 'string' ? n.params.ref : '';
  const paramCount =
    isContainer && ref
      ? (validation.subgraph_params[ref] ?? 0) *
        (n.op === 'RepeatBlock' && !n.params.share_weights ? Number(n.params.repeat ?? 1) : 1)
      : diag?.params;

  return {
    nodeId: n.id,
    op: n.op,
    label: n.label ?? n.op,
    params: n.params,
    inDomain,
    outShapeLabel: outSh?.label,
    outDomain: outSh?.domain,
    paramCount,
    gradNorm: diag?.grad_norm,
    gradHealth: diag?.grad_health ?? 'ok',
    isContainer,
    onDrillDown,
  };
}

function edgeDomainColor(domain?: string): string {
  if (domain === 'Tokens') return DOMAIN_EDGE_COLOR.Tokens;
  if (domain === 'Mesh') return DOMAIN_EDGE_COLOR.Mesh;
  if (domain === 'Spectral') return DOMAIN_EDGE_COLOR.Spectral;
  return DOMAIN_EDGE_COLOR.Grid;
}

function edgeDashArray(domain?: string): string | undefined {
  if (domain === 'Tokens') return '6 3';
  if (domain === 'Mesh') return '2 3';
  if (domain === 'Spectral') return '3 3';
  return undefined;
}

function miniMapNodeColor(node: Node): string {
  const dom = (node.data as AtmosFlowNodeData | undefined)?.outDomain;
  return edgeDomainColor(dom);
}

function buildRfEdge(
  e: EdgeSpec,
  edgeShapes: Record<string, { label?: string; domain?: string }>,
  selected: boolean
): Edge {
  const sh = edgeShapes[e.id];
  const color = edgeDomainColor(sh?.domain);
  const strokeDasharray = edgeDashArray(sh?.domain);
  return {
    id: e.id,
    source: e.source,
    sourceHandle: e.source_handle,
    target: e.target,
    targetHandle: e.target_handle,
    selected,
    label: sh?.label,
    markerEnd: {
      type: MarkerType.ArrowClosed,
      width: 14,
      height: 14,
      color: selected ? '#0f2233' : color,
    },
    style: {
      stroke: selected ? '#0f2233' : color,
      strokeWidth: selected ? 2.5 : 1.85,
      ...(strokeDasharray ? { strokeDasharray } : {}),
    },
    labelBgPadding: [4, 2] as [number, number],
    labelBgBorderRadius: 3,
  };
}

interface ModelEditorProps {
  ir: ModelIR;
  presets: ModelIR[];
  savedModels: SavedModelRecord[];
  isDirty: boolean;
  dataset: DatasetConfig;
  validation: ValidationResult;
  health: HealthInfo;
  canUndo?: boolean;
  canRedo?: boolean;
  onUndo?: () => void;
  onRedo?: () => void;
  onChangeIR: (next: ModelIR, options?: { layoutOnly?: boolean }) => void;
  onSelectPreset: (preset: ModelIR) => void;
  onSaveModel: (ir: ModelIR, modelId?: string, folder?: string) => Promise<boolean>;
  onPatchModel: (modelId: string, patch: { folder?: string; name?: string; description?: string }) => Promise<boolean>;
  onDeleteModel: (modelId: string) => Promise<void>;
}

function ModelEditorInner({
  ir,
  presets,
  savedModels,
  isDirty,
  dataset,
  validation,
  health,
  canUndo = false,
  canRedo = false,
  onUndo,
  onRedo,
  onChangeIR,
  onSelectPreset,
  onSaveModel,
  onPatchModel,
  onDeleteModel,
}: ModelEditorProps) {
  const { fitView } = useReactFlow();
  const [activeSubgraph, setActiveSubgraph] = useState<string | null>(null);
  const [leftTab, setLeftTab] = useState<'models' | 'palette'>('models');
  const [modelSearch, setModelSearch] = useState('');
  const [currentModelFolder, setCurrentModelFolder] = useState('');
  const [collapsedFolders, setCollapsedFolders] = useState<Record<string, boolean>>({});
  const [showPresets, setShowPresets] = useState(true);
  const [editingFolderId, setEditingFolderId] = useState<string | null>(null);
  const [editingFolderVal, setEditingFolderVal] = useState('');
  const [confirmDeleteModelId, setConfirmDeleteModelId] = useState<string | null>(null);
  const [resetEpoch, setResetEpoch] = useState<number>(0);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [showDomainGuide, setShowDomainGuide] = useState(false);
  const [modalMode, setModalMode] = useState<'none' | 'code' | 'json' | 'new_model'>('none');
  const [codeContent, setCodeContent] = useState<string>('');
  const [codeFilename, setCodeFilename] = useState<string>('model.py');
  const [copied, setCopied] = useState(false);
  const [dryRunResult, setDryRunResult] = useState<DryRunResult | null>(null);
  const [dryRunning, setDryRunning] = useState(false);
  const [savingModel, setSavingModel] = useState(false);

  // New Model Wizard state
  const [wizName, setWizName] = useState('my-custom-weather-v1');
  const [wizDesc, setWizDesc] = useState('カスタム構成の 64×32 全球気象モデル');
  const [wizSkeleton, setWizSkeleton] = useState<ModelSkeletonKind>('minimal_grid');
  const [wizDim, setWizDim] = useState(64);
  const [wizRepeat, setWizRepeat] = useState(4);
  const [wizHead, setWizHead] = useState<'residual' | 'direct'>('residual');

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const nodeSeqRef = useRef<number>(100);

  const irRef = useRef(ir);
  irRef.current = ir;

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      const key = e.key.toLowerCase();
      if (key === 'z' && !e.shiftKey) {
        if (canUndo && onUndo) {
          e.preventDefault();
          onUndo();
          setNotice('1つ前の状態に戻しました (Undo)');
        }
      } else if (key === 'y' || (key === 'z' && e.shiftKey)) {
        if (canRedo && onRedo) {
          e.preventDefault();
          onRedo();
          setNotice('操作をやり直しました (Redo)');
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [canUndo, canRedo, onUndo, onRedo]);

  const modelFolders = useMemo(() => {
    const s = new Set<string>();
    for (const m of savedModels) {
      const f = (m.folder ?? '').trim();
      if (f) s.add(f);
    }
    return Array.from(s).sort((a, b) => a.localeCompare(b, 'ja'));
  }, [savedModels]);

  const groupedSavedModels = useMemo(() => {
    const q = modelSearch.trim().toLowerCase();
    const filtered = savedModels.filter((rec) => {
      if (!q) return true;
      return (
        rec.ir.name.toLowerCase().includes(q) ||
        (rec.ir.description ?? '').toLowerCase().includes(q) ||
        (rec.folder ?? '').toLowerCase().includes(q)
      );
    });
    const map = new Map<string, SavedModelRecord[]>();
    for (const rec of filtered) {
      const key = (rec.folder ?? '').trim() || '';
      const arr = map.get(key) ?? [];
      arr.push(rec);
      map.set(key, arr);
    }
    const entries = Array.from(map.entries()).sort(([a], [b]) => {
      if (!a && b) return 1;
      if (a && !b) return -1;
      return a.localeCompare(b, 'ja');
    });
    return { totalFiltered: filtered.length, entries };
  }, [savedModels, modelSearch]);

  const effectiveSubgraph = activeSubgraph && ir.subgraphs[activeSubgraph] ? activeSubgraph : null;

  const pruneOrphanSubgraphs = (macro: GraphSpec, subgraphs: Record<string, GraphSpec>): Record<string, GraphSpec> => {
    const referenced = new Set<string>();
    for (const n of macro.nodes) {
      if ((n.op === 'Subgraph' || n.op === 'RepeatBlock') && typeof n.params.ref === 'string' && n.params.ref) {
        referenced.add(n.params.ref);
      }
    }
    const next: Record<string, GraphSpec> = {};
    for (const [k, v] of Object.entries(subgraphs)) {
      if (referenced.has(k)) next[k] = v;
    }
    return next;
  };

  const currentGraph: GraphSpec = useMemo(() => {
    if (effectiveSubgraph) return ir.subgraphs[effectiveSubgraph];
    return ir.macro_graph;
  }, [effectiveSubgraph, ir]);

  const graphKey = `${effectiveSubgraph ?? 'macro'}:${resetEpoch}`;
  const [syncedGraphKey, setSyncedGraphKey] = useState(graphKey);

  const handleDrillDown = useCallback((targetRef: string) => {
    if (irRef.current.subgraphs[targetRef]) {
      setActiveSubgraph(targetRef);
      setLeftTab('palette');
      setSelectedNodeId(null);
      setSelectedEdgeId(null);
    }
  }, []);

  const updateCurrentGraph = useCallback(
    (updater: (g: GraphSpec) => GraphSpec, options?: { layoutOnly?: boolean }) => {
      const latest = irRef.current;
      if (effectiveSubgraph && latest.subgraphs[effectiveSubgraph]) {
        onChangeIR(
          {
            ...latest,
            subgraphs: {
              ...latest.subgraphs,
              [effectiveSubgraph]: updater(latest.subgraphs[effectiveSubgraph]),
            },
          },
          options
        );
      } else {
        onChangeIR(
          {
            ...latest,
            macro_graph: updater(latest.macro_graph),
          },
          options
        );
      }
    },
    [effectiveSubgraph, onChangeIR]
  );

  const flash = (msg: string) => {
    setNotice(msg);
    window.setTimeout(() => setNotice((cur) => (cur === msg ? null : cur)), 2800);
  };

  // Keep React Flow nodes & edges in controlled local state so React Flow's internal
  // `measured` dimensions, `dragging` state, and object identity stay intact across
  // drags, zooms, selections, and async validation updates (preventing unmount/visibility flicker).
  const [rfNodes, setRfNodes] = useState<Node<AtmosFlowNodeData>[]>(() => {
    const scope = effectiveSubgraph ?? 'macro';
    const nodeShapes = effectiveSubgraph
      ? validation.subgraph_node_shapes[effectiveSubgraph] ?? {}
      : validation.macro_node_shapes;
    const edgeShapes = effectiveSubgraph
      ? validation.subgraph_edge_shapes[effectiveSubgraph] ?? {}
      : validation.macro_edge_shapes;
    return currentGraph.nodes.map((n) => ({
      id: n.id,
      type: 'atmosNode',
      position: { x: n.ui.x, y: n.ui.y },
      selected: false,
      deletable: !PROTECTED_IO_OPS.has(n.op),
      data: buildRfNodeData(n, scope, nodeShapes, currentGraph.edges, edgeShapes, validation, handleDrillDown),
    }));
  });

  const [rfEdges, setRfEdges] = useState<Edge[]>(() => {
    const edgeShapes = effectiveSubgraph
      ? validation.subgraph_edge_shapes[effectiveSubgraph] ?? {}
      : validation.macro_edge_shapes;
    return currentGraph.edges.map((e) => buildRfEdge(e, edgeShapes, false));
  });

  // Synchronously reset nodes/edges when switching preset or drilling into a subgraph
  if (syncedGraphKey !== graphKey) {
    const scope = effectiveSubgraph ?? 'macro';
    const nodeShapes = effectiveSubgraph
      ? validation.subgraph_node_shapes[effectiveSubgraph] ?? {}
      : validation.macro_node_shapes;
    const edgeShapes = effectiveSubgraph
      ? validation.subgraph_edge_shapes[effectiveSubgraph] ?? {}
      : validation.macro_edge_shapes;
    setSyncedGraphKey(graphKey);
    setRfNodes(
      currentGraph.nodes.map((n) => ({
        id: n.id,
        type: 'atmosNode',
        position: { x: n.ui.x, y: n.ui.y },
        selected: false,
        deletable: !PROTECTED_IO_OPS.has(n.op),
        data: buildRfNodeData(n, scope, nodeShapes, currentGraph.edges, edgeShapes, validation, handleDrillDown),
      }))
    );
    setRfEdges(currentGraph.edges.map((e) => buildRfEdge(e, edgeShapes, false)));
  }

  // Merge IR / validation updates into rfNodes WITHOUT wiping `measured` or unchanged references
  useEffect(() => {
    const scope = effectiveSubgraph ?? 'macro';
    const nodeShapes = effectiveSubgraph
      ? validation.subgraph_node_shapes[effectiveSubgraph] ?? {}
      : validation.macro_node_shapes;
    const edgeShapes = effectiveSubgraph
      ? validation.subgraph_edge_shapes[effectiveSubgraph] ?? {}
      : validation.macro_edge_shapes;

    setRfNodes((prev) => {
      const prevMap = new Map(prev.map((pn) => [pn.id, pn]));
      let changed = prev.length !== currentGraph.nodes.length;
      const next = currentGraph.nodes.map((n, idx) => {
        const existing = prevMap.get(n.id);
        const nextData = buildRfNodeData(
          n,
          scope,
          nodeShapes,
          currentGraph.edges,
          edgeShapes,
          validation,
          handleDrillDown
        );
        if (!existing) {
          changed = true;
          return {
            id: n.id,
            type: 'atmosNode',
            position: { x: n.ui.x, y: n.ui.y },
            selected: n.id === selectedNodeId,
            deletable: !PROTECTED_IO_OPS.has(n.op),
            data: nextData,
          };
        }
        const posChanged =
          !existing.dragging &&
          (existing.position.x !== n.ui.x || existing.position.y !== n.ui.y);
        const dataChanged = !sameNodeData(existing.data, nextData);
        if (prev[idx]?.id !== n.id) changed = true;
        if (!posChanged && !dataChanged) {
          return existing;
        }
        changed = true;
        return {
          ...existing,
          position: posChanged ? { x: n.ui.x, y: n.ui.y } : existing.position,
          data: dataChanged ? nextData : existing.data,
        };
      });
      return changed ? next : prev;
    });
  }, [effectiveSubgraph, currentGraph.edges, currentGraph.nodes, graphKey, handleDrillDown, selectedNodeId, validation]);

  // Merge IR / validation edge updates into rfEdges while preserving selection & references
  useEffect(() => {
    const edgeShapes = effectiveSubgraph
      ? validation.subgraph_edge_shapes[effectiveSubgraph] ?? {}
      : validation.macro_edge_shapes;

    setRfEdges((prev) => {
      const prevMap = new Map(prev.map((pe) => [pe.id, pe]));
      let changed = prev.length !== currentGraph.edges.length;
      const next = currentGraph.edges.map((e, idx) => {
        const existing = prevMap.get(e.id);
        const isSelected = e.id === selectedEdgeId;
        const sh = edgeShapes[e.id];
        const color = edgeDomainColor(sh?.domain);
        const strokeDasharray = edgeDashArray(sh?.domain);
        const stroke = isSelected ? '#0f2233' : color;
        const strokeWidth = isSelected ? 2.5 : 1.85;
        if (
          existing &&
          existing.source === e.source &&
          existing.sourceHandle === e.source_handle &&
          existing.target === e.target &&
          existing.targetHandle === e.target_handle &&
          Boolean(existing.selected) === isSelected &&
          existing.label === sh?.label &&
          existing.style?.stroke === stroke &&
          existing.style?.strokeWidth === strokeWidth &&
          existing.style?.strokeDasharray === strokeDasharray
        ) {
          if (prev[idx]?.id !== e.id) changed = true;
          return existing;
        }
        changed = true;
        return buildRfEdge(e, edgeShapes, isSelected);
      });
      return changed ? next : prev;
    });
  }, [effectiveSubgraph, currentGraph.edges, graphKey, selectedEdgeId, validation]);

  const onNodesChange: OnNodesChange<Node<AtmosFlowNodeData>> = useCallback(
    (changes) => {
      const protectedIds = new Set(
        currentGraph.nodes.filter((n) => PROTECTED_IO_OPS.has(n.op)).map((n) => n.id)
      );
      const list = changes.toArray();
      const filteredList = list.filter((ch) => !(ch.type === 'remove' && protectedIds.has(ch.id)));
      const blockedProtected = filteredList.length !== list.length;
      const effectiveChanges = blockedProtected ? new NodeChangeset(filteredList) : changes;

      const removedIds = new Set<string>();
      let selectedId: string | undefined;
      const deselectedIds = new Set<string>();
      for (const ch of filteredList) {
        if (ch.type === 'remove') {
          removedIds.add(ch.id);
        } else if (ch.type === 'select') {
          if (ch.selected) selectedId = ch.id;
          else deselectedIds.add(ch.id);
        }
      }

      if (blockedProtected) {
        flash('入出力ポートノードは削除できません。');
      }

      setRfNodes((prev) => effectiveChanges.applyTo(prev));

      if (selectedId !== undefined) {
        setSelectedNodeId(selectedId);
        setSelectedEdgeId(null);
      } else if (deselectedIds.size > 0) {
        setSelectedNodeId((cur) => (cur && deselectedIds.has(cur) ? null : cur));
      }

      if (removedIds.size > 0) {
        const latest = irRef.current;
        if (!effectiveSubgraph) {
          const nextMacro: GraphSpec = {
            ...latest.macro_graph,
            nodes: latest.macro_graph.nodes.filter((n) => !removedIds.has(n.id)),
            edges: latest.macro_graph.edges.filter((e) => !removedIds.has(e.source) && !removedIds.has(e.target)),
          };
          onChangeIR({
            ...latest,
            macro_graph: nextMacro,
            subgraphs: pruneOrphanSubgraphs(nextMacro, latest.subgraphs),
          });
        } else {
          updateCurrentGraph((g) => ({
            ...g,
            nodes: g.nodes.filter((n) => !removedIds.has(n.id)),
            edges: g.edges.filter((e) => !removedIds.has(e.source) && !removedIds.has(e.target)),
          }));
        }
      }
    },
    [currentGraph.nodes, effectiveSubgraph, onChangeIR, updateCurrentGraph]
  );

  const onNodeDragStop: OnNodeDrag<Node<AtmosFlowNodeData>> = useCallback(
    (_event, _node, draggedNodes) => {
      const posMap = new Map<string, { x: number; y: number }>();
      for (const dn of draggedNodes) {
        posMap.set(dn.id, { x: dn.position.x, y: dn.position.y });
      }
      if (posMap.size === 0) return;
      updateCurrentGraph(
        (g) => ({
          ...g,
          nodes: g.nodes.map((n) => (posMap.has(n.id) ? { ...n, ui: posMap.get(n.id)! } : n)),
        }),
        { layoutOnly: true }
      );
    },
    [updateCurrentGraph]
  );

  const onEdgesChange: OnEdgesChange<Edge> = useCallback(
    (changes) => {
      const list = changes.toArray();
      const removed = new Set<string>();
      let selectedId: string | undefined;
      const deselectedIds = new Set<string>();
      for (const ch of list) {
        if (ch.type === 'remove') {
          removed.add(ch.id);
        } else if (ch.type === 'select') {
          if (ch.selected) selectedId = ch.id;
          else deselectedIds.add(ch.id);
        }
      }

      setRfEdges((prev) => changes.applyTo(prev));

      if (selectedId !== undefined) {
        setSelectedEdgeId(selectedId);
        setSelectedNodeId(null);
      } else if (deselectedIds.size > 0) {
        setSelectedEdgeId((cur) => (cur && deselectedIds.has(cur) ? null : cur));
      }

      if (removed.size > 0) {
        updateCurrentGraph((g) => ({ ...g, edges: g.edges.filter((e) => !removed.has(e.id)) }));
      }
    },
    [updateCurrentGraph]
  );

  const onConnect = useCallback(
    (conn: Connection) => {
      if (!conn.source || !conn.target) return;
      const newEdge: EdgeSpec = {
        id: `e_${Date.now().toString(36)}`,
        source: conn.source,
        source_handle: conn.sourceHandle ?? 'out',
        target: conn.target,
        target_handle: conn.targetHandle ?? 'in',
      };
      updateCurrentGraph((g) => ({
        ...g,
        edges: [
          ...g.edges.filter(
            (e) => !(e.target === newEdge.target && e.target_handle === newEdge.target_handle)
          ),
          newEdge,
        ],
      }));
      flash(`接続を更新: ${newEdge.source} → ${newEdge.target}`);
    },
    [updateCurrentGraph]
  );

  const handlePaneClick = useCallback(() => {
    setSelectedNodeId(null);
    setSelectedEdgeId(null);
  }, []);

  const selectedNode: NodeSpec | undefined = currentGraph.nodes.find((n) => n.id === selectedNodeId);
  const selectedEdge: EdgeSpec | undefined = currentGraph.edges.find((e) => e.id === selectedEdgeId);

  const handleAddNode = (op: string) => {
    const meta = NODE_CATALOG[op];
    if (!meta) return;
    nodeSeqRef.current += 1;
    const seq = nodeSeqRef.current;
    const id = `${op.toLowerCase().slice(0, 6)}_${seq}`;

    // If an edge is currently selected, splice the new node directly between its source and target!
    if (selectedEdge && meta.inputs.length > 0 && meta.outputs.length > 0) {
      const srcNode = currentGraph.nodes.find((n) => n.id === selectedEdge.source);
      const tgtNode = currentGraph.nodes.find((n) => n.id === selectedEdge.target);
      const srcX = srcNode?.ui.x ?? 100;
      const srcY = srcNode?.ui.y ?? 160;
      const tgtX = tgtNode?.ui.x ?? srcX + 260;
      const tgtY = tgtNode?.ui.y ?? srcY;
      const needsShift = tgtX - srcX < 460;
      const shiftX = needsShift ? Math.max(240, 480 - (tgtX - srcX)) : 0;
      const newX = needsShift ? srcX + 240 : Math.round((srcX + tgtX) / 2);
      const newY = Math.round((srcY + tgtY) / 2);

      const newNode: NodeSpec = {
        id,
        op,
        label: meta.shortLabel,
        params: { ...meta.defaultParams },
        ui: { x: newX, y: newY },
      };
      const inHandle = meta.inputs[0]?.id ?? 'in';
      const outHandle = meta.outputs[0]?.id ?? 'out';
      const edgeIn: EdgeSpec = {
        id: `e_spl_in_${seq}`,
        source: selectedEdge.source,
        source_handle: selectedEdge.source_handle,
        target: id,
        target_handle: inHandle,
      };
      const edgeOut: EdgeSpec = {
        id: `e_spl_out_${seq}`,
        source: id,
        source_handle: outHandle,
        target: selectedEdge.target,
        target_handle: selectedEdge.target_handle,
      };

      updateCurrentGraph((g) => ({
        ...g,
        nodes: [
          ...g.nodes.map((n) =>
            needsShift && n.ui.x >= tgtX ? { ...n, ui: { ...n.ui, x: n.ui.x + shiftX } } : n
          ),
          newNode,
        ],
        edges: [
          ...g.edges.filter((e) => e.id !== selectedEdge.id),
          edgeIn,
          edgeOut,
        ],
      }));
      setSelectedEdgeId(null);
      setSelectedNodeId(id);
      const srcLabel = srcNode?.label ?? selectedEdge.source;
      const tgtLabel = tgtNode?.label ?? selectedEdge.target;
      flash(`配線 (${srcLabel} → ${tgtLabel}) の間に '${meta.shortLabel}' を割り込み挿入しました！`);
      return;
    }

    const maxX = Math.max(80, ...currentGraph.nodes.map((n) => n.ui.x));
    const newNode: NodeSpec = {
      id,
      op,
      label: meta.shortLabel,
      params: { ...meta.defaultParams },
      ui: { x: Math.min(maxX, 640) + (seq % 4) * 32, y: 270 + (seq % 3) * 28 },
    };
    updateCurrentGraph((g) => ({ ...g, nodes: [...g.nodes, newNode] }));
    setSelectedNodeId(id);
    flash(`ノード '${meta.shortLabel}' を追加しました。エッジ選択中なら途中に割り込み挿入もできます。`);
  };

  const handleUpdateParam = (key: string, value: string | number | boolean) => {
    if (!selectedNode) return;
    updateCurrentGraph((g) => ({
      ...g,
      nodes: g.nodes.map((n) =>
        n.id === selectedNode.id ? { ...n, params: { ...n.params, [key]: value } } : n
      ),
    }));
  };

  const handleDeleteSelected = () => {
    if (selectedNode) {
      if (['WeatherInput', 'ForecastHead', 'Input', 'Output'].includes(selectedNode.op)) {
        flash('入出力ポートノードは削除できません。');
        return;
      }
      if (!effectiveSubgraph) {
        const latest = irRef.current;
        const nextMacro: GraphSpec = {
          ...latest.macro_graph,
          nodes: latest.macro_graph.nodes.filter((n) => n.id !== selectedNode.id),
          edges: latest.macro_graph.edges.filter((e) => e.source !== selectedNode.id && e.target !== selectedNode.id),
        };
        onChangeIR({
          ...latest,
          macro_graph: nextMacro,
          subgraphs: pruneOrphanSubgraphs(nextMacro, latest.subgraphs),
        });
      } else {
        updateCurrentGraph((g) => ({
          ...g,
          nodes: g.nodes.filter((n) => n.id !== selectedNode.id),
          edges: g.edges.filter((e) => e.source !== selectedNode.id && e.target !== selectedNode.id),
        }));
      }
      setSelectedNodeId(null);
    } else if (selectedEdge) {
      updateCurrentGraph((g) => ({
        ...g,
        edges: g.edges.filter((e) => e.id !== selectedEdge.id),
      }));
      setSelectedEdgeId(null);
    }
  };

  const handleUnroll = () => {
    if (!selectedNode || selectedNode.op !== 'RepeatBlock') return;
    const ref = String(selectedNode.params.ref ?? '');
    const rep = Math.max(2, Number(selectedNode.params.repeat ?? 2));
    const origSg = ir.subgraphs[ref];
    if (!origSg) return;

    const newSubgraphs = { ...ir.subgraphs };
    const newNodes: NodeSpec[] = [];
    const ids: string[] = [];
    for (let i = 0; i < rep; i++) {
      const subKey = `${ref}_L${i + 1}`;
      newSubgraphs[subKey] = JSON.parse(JSON.stringify(origSg));
      const nid = `${selectedNode.id}_L${i + 1}`;
      ids.push(nid);
      newNodes.push({
        id: nid,
        op: 'Subgraph',
        label: `${ref} #${i + 1}`,
        params: { ref: subKey },
        ui: { x: selectedNode.ui.x + i * 240, y: selectedNode.ui.y },
      });
    }
    const inc = ir.macro_graph.edges.filter((e) => e.target === selectedNode.id);
    const out = ir.macro_graph.edges.filter((e) => e.source === selectedNode.id);
    const keptEdges = ir.macro_graph.edges.filter(
      (e) => e.source !== selectedNode.id && e.target !== selectedNode.id
    );
    const rewired: EdgeSpec[] = [
      ...inc.map((e) => ({ ...e, target: ids[0] })),
      ...ids.slice(0, -1).map((id, i) => ({
        id: `unr_${i}_${Date.now().toString(36)}`,
        source: id,
        source_handle: 'out',
        target: ids[i + 1],
        target_handle: 'in',
      })),
      ...out.map((e) => ({ ...e, source: ids[ids.length - 1] })),
    ];
    const keptNodes = ir.macro_graph.nodes.filter((n) => n.id !== selectedNode.id);
    const nextMacro = autoLayoutGraph({
      ...ir.macro_graph,
      nodes: [...keptNodes, ...newNodes],
      edges: [...keptEdges, ...rewired],
    });
    onChangeIR({ ...ir, macro_graph: nextMacro, subgraphs: newSubgraphs });
    setSelectedNodeId(ids[0]);
    flash(`RepeatBlock を ${rep} 層の個別ブロックに展開しました！各層を別々に改造できます。`);
  };

  const handleToggleLN = () => {
    if (!effectiveSubgraph) {
      // Find first RepeatBlock subgraph and toggle it
      const rb = ir.macro_graph.nodes.find((n) => n.op === 'RepeatBlock');
      const ref = rb ? String(rb.params.ref ?? '') : Object.keys(ir.subgraphs)[0];
      if (!ref || !ir.subgraphs[ref]) return;
      const res = togglePrePostLN(ir.subgraphs[ref]);
      if (res.switchedTo) {
        onChangeIR({ ...ir, subgraphs: { ...ir.subgraphs, [ref]: res.graph } });
        flash(`${ref} を ${res.switchedTo === 'post' ? 'Post-LN' : 'Pre-LN'} に切り替えました。`);
      }
      return;
    }
    const res = togglePrePostLN(currentGraph);
    if (res.switchedTo) {
      updateCurrentGraph(() => res.graph);
      flash(`${effectiveSubgraph} を ${res.switchedTo === 'post' ? 'Post-LN' : 'Pre-LN'} に切り替えました。`);
    } else {
      flash('このブロックには自動切替できる Norm + Mixer + Add パターンがありません。');
    }
  };

  const handleExportCode = async () => {
    setCopied(false);
    setModalMode('code');
    setCodeContent('# PyTorch コードを生成中...');
    const remote = await codegenRemote(ir, dataset);
    if (remote) {
      setCodeContent(remote.code);
      setCodeFilename(remote.filename);
    } else {
      setCodeContent(buildFallbackPyTorchCode(ir, dataset));
      setCodeFilename(`${ir.name.replace(/-/g, '_')}_model.py`);
    }
  };

  const handleExportJson = () => {
    setCopied(false);
    setCodeContent(JSON.stringify(ir, null, 2));
    setCodeFilename(`${ir.name}.json`);
    setModalMode('json');
  };

  const handleDownloadModal = () => {
    const blob = new Blob([codeContent], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = codeFilename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportJson = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result)) as ModelIR;
        if (parsed.macro_graph && parsed.subgraphs) {
          onChangeIR(parsed);
          setActiveSubgraph(null);
          setSelectedNodeId(null);
          setSelectedEdgeId(null);
          setResetEpoch((v) => v + 1);
          flash(`JSON IR '${parsed.name}' を読み込みました。`);
        }
      } catch {
        flash('JSON ファイルの形式が正しくありません。');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleSaveCurrentModel = async () => {
    setSavingModel(true);
    const ok = await onSaveModel(cloneIR(ir), undefined, currentModelFolder.trim());
    setSavingModel(false);
    flash(ok ? `マイモデル '${ir.name}' を保存しました。` : 'モデルの保存に失敗しました（オフラインまたはエラー）。');
  };

  const handleDuplicateCurrentModel = async () => {
    const copy = cloneIR(ir);
    const suffix = Date.now().toString(36).slice(-3);
    copy.name = `${ir.name.replace(/-copy.*$/, '')}-copy-${suffix}`;
    onSelectPreset(copy);
    setActiveSubgraph(null);
    setSelectedNodeId(null);
    setSelectedEdgeId(null);
    setResetEpoch((v) => v + 1);
    await onSaveModel(copy, undefined, currentModelFolder.trim());
    flash(`'${copy.name}' として複製・保存しました。`);
  };

  const handleCreateFromWizard = async () => {
    const created = buildModelFromWizard({
      name: wizName,
      description: wizDesc,
      skeleton: wizSkeleton,
      dim: wizDim,
      repeat: wizRepeat,
      headMode: wizHead,
      currentIR: ir,
    });
    onSelectPreset(created);
    setActiveSubgraph(null);
    setSelectedNodeId(null);
    setSelectedEdgeId(null);
    setResetEpoch((v) => v + 1);
    setModalMode('none');
    await onSaveModel(created, undefined, currentModelFolder.trim());
    flash(`新規モデル '${created.name}' を作成・保存しました！`);
  };

  const handleAddMacroBlock = () => {
    // Clone the first RepeatBlock's subgraph (or create a fresh Grid residual block)
    const existingRb = ir.macro_graph.nodes.find((n) => n.op === 'RepeatBlock');
    const templateRef = existingRb ? String(existingRb.params.ref ?? '') : '';
    const templateSg = templateRef && ir.subgraphs[templateRef] ? ir.subgraphs[templateRef] : null;
    let idx = Object.keys(ir.subgraphs).length + 1;
    while (ir.subgraphs[`stage_block_${idx}`]) idx += 1;
    const newSgKey = `stage_block_${idx}`;
    const newSg: GraphSpec = templateSg
      ? (JSON.parse(JSON.stringify(templateSg)) as GraphSpec)
      : {
          domain: 'Grid',
          nodes: [
            { id: 'in', op: 'Input', label: 'Input', params: {}, ui: { x: 40, y: 120 } },
            { id: 'ln1', op: 'LayerNorm', label: 'LayerNorm', params: { eps: 1e-5 }, ui: { x: 310, y: 40 } },
            { id: 'mlp1', op: 'MLP', label: 'MLP', params: { hidden_dim: 128, act: 'gelu' }, ui: { x: 600, y: 40 } },
            { id: 'add1', op: 'Add', label: 'Residual Add', params: {}, ui: { x: 890, y: 120 } },
            { id: 'out', op: 'Output', label: 'Output', params: {}, ui: { x: 1160, y: 120 } },
          ],
          edges: [
            { id: 'b1', source: 'in', source_handle: 'out', target: 'ln1', target_handle: 'in' },
            { id: 'b2', source: 'ln1', source_handle: 'out', target: 'mlp1', target_handle: 'in' },
            { id: 'b3', source: 'in', source_handle: 'out', target: 'add1', target_handle: 'a' },
            { id: 'b4', source: 'mlp1', source_handle: 'out', target: 'add1', target_handle: 'b' },
            { id: 'b5', source: 'add1', source_handle: 'out', target: 'out', target_handle: 'in' },
          ],
        };

    const newNodeId = `proc_${idx}`;
    const newNode: NodeSpec = {
      id: newNodeId,
      op: 'RepeatBlock',
      label: `Processor Stage ${idx} ×2`,
      params: { ref: newSgKey, repeat: 2, share_weights: false },
      ui: { x: 760, y: 120 },
    };

    let nextEdges = [...ir.macro_graph.edges];
    const rbOutEdge = existingRb
      ? ir.macro_graph.edges.find((e) => e.source === existingRb.id)
      : undefined;

    if (rbOutEdge) {
      // Splice right after existing RepeatBlock to preserve bottleneck/domain compatibility (UNet/ViT/GNN/AFNO)
      nextEdges = nextEdges.filter((e) => e.id !== rbOutEdge.id);
      nextEdges.push(
        {
          id: `e_in_${newNodeId}`,
          source: rbOutEdge.source,
          source_handle: rbOutEdge.source_handle,
          target: newNodeId,
          target_handle: 'in',
        },
        {
          id: `e_out_${newNodeId}`,
          source: newNodeId,
          source_handle: 'out',
          target: rbOutEdge.target,
          target_handle: rbOutEdge.target_handle,
        }
      );
    } else {
      // Fallback: splice before the node feeding ForecastHead (usually Decoder)
      const headNode = ir.macro_graph.nodes.find((n) => n.op === 'ForecastHead');
      const decEdge = headNode
        ? ir.macro_graph.edges.find((e) => e.target === headNode.id && e.target_handle !== 'base')
        : undefined;
      const decNodeId = decEdge?.source;
      const incomingToDec = decNodeId ? ir.macro_graph.edges.find((e) => e.target === decNodeId) : undefined;

      if (incomingToDec && decNodeId) {
        nextEdges = nextEdges.filter((e) => e.id !== incomingToDec.id);
        nextEdges.push(
          {
            id: `e_in_${newNodeId}`,
            source: incomingToDec.source,
            source_handle: incomingToDec.source_handle,
            target: newNodeId,
            target_handle: 'in',
          },
          {
            id: `e_out_${newNodeId}`,
            source: newNodeId,
            source_handle: 'out',
            target: decNodeId,
            target_handle: incomingToDec.target_handle,
          }
        );
      }
    }

    const nextMacro = autoLayoutGraph({
      ...ir.macro_graph,
      nodes: [...ir.macro_graph.nodes, newNode],
      edges: nextEdges,
    });
    onChangeIR({
      ...ir,
      macro_graph: nextMacro,
      subgraphs: { ...ir.subgraphs, [newSgKey]: newSg },
    });
    setSelectedNodeId(newNodeId);
    flash(`新規 Processor ブロック '${newSgKey}' を挿入しました。ダブルクリックで中身を編集できます。`);
  };

  const handleAddMacroBranchSubgraph = () => {
    let idx = Object.keys(ir.subgraphs).length + 1;
    while (ir.subgraphs[`branch_block_${idx}`]) idx += 1;
    const newSgKey = `branch_block_${idx}`;
    const newSg: GraphSpec = {
      domain: 'Grid',
      nodes: [
        { id: 'in', op: 'Input', label: 'Input', params: { port: 'in' }, ui: { x: 40, y: 120 } },
        { id: 'ln1', op: 'LayerNorm', label: 'LayerNorm', params: { eps: 1e-5 }, ui: { x: 340, y: 120 } },
        { id: 'lin1', op: 'Linear', label: 'Linear (64)', params: { out_dim: 64 }, ui: { x: 640, y: 120 } },
        { id: 'out', op: 'Output', label: 'Output', params: { port: 'out' }, ui: { x: 940, y: 120 } },
      ],
      edges: [
        { id: 'br1', source: 'in', source_handle: 'out', target: 'ln1', target_handle: 'in' },
        { id: 'br2', source: 'ln1', source_handle: 'out', target: 'lin1', target_handle: 'in' },
        { id: 'br3', source: 'lin1', source_handle: 'out', target: 'out', target_handle: 'in' },
      ],
    };

    const newNodeId = `branch_${idx}`;
    if (selectedEdge && !effectiveSubgraph) {
      const srcNode = ir.macro_graph.nodes.find((n) => n.id === selectedEdge.source);
      const tgtNode = ir.macro_graph.nodes.find((n) => n.id === selectedEdge.target);
      const srcX = srcNode?.ui.x ?? 100;
      const srcY = srcNode?.ui.y ?? 160;
      const tgtX = tgtNode?.ui.x ?? srcX + 260;
      const tgtY = tgtNode?.ui.y ?? srcY;
      const needsShift = tgtX - srcX < 460;
      const shiftX = needsShift ? Math.max(240, 480 - (tgtX - srcX)) : 0;
      const newX = needsShift ? srcX + 240 : Math.round((srcX + tgtX) / 2);
      const newY = Math.round((srcY + tgtY) / 2);

      const newNode: NodeSpec = {
        id: newNodeId,
        op: 'Subgraph',
        label: `Branch Subgraph #${idx}`,
        params: { ref: newSgKey },
        ui: { x: newX, y: newY },
      };
      const nextMacro: GraphSpec = {
        ...ir.macro_graph,
        nodes: [
          ...ir.macro_graph.nodes.map((n) =>
            needsShift && n.ui.x >= tgtX ? { ...n, ui: { ...n.ui, x: n.ui.x + shiftX } } : n
          ),
          newNode,
        ],
        edges: [
          ...ir.macro_graph.edges.filter((e) => e.id !== selectedEdge.id),
          {
            id: `e_br_in_${idx}`,
            source: selectedEdge.source,
            source_handle: selectedEdge.source_handle,
            target: newNodeId,
            target_handle: 'in',
          },
          {
            id: `e_br_out_${idx}`,
            source: newNodeId,
            source_handle: 'out',
            target: selectedEdge.target,
            target_handle: selectedEdge.target_handle,
          },
        ],
      };
      onChangeIR({
        ...ir,
        macro_graph: nextMacro,
        subgraphs: { ...ir.subgraphs, [newSgKey]: newSg },
      });
      setSelectedEdgeId(null);
      setSelectedNodeId(newNodeId);
      flash(`サブグラフ '${newSgKey}' を選択中の配線へ割り込み挿入しました。ダブルクリックで編集できます。`);
      return;
    }

    const newNode: NodeSpec = {
      id: newNodeId,
      op: 'Subgraph',
      label: `Branch Subgraph #${idx}`,
      params: { ref: newSgKey },
      ui: { x: 680, y: 295 },
    };
    onChangeIR({
      ...ir,
      macro_graph: {
        ...ir.macro_graph,
        nodes: [...ir.macro_graph.nodes, newNode],
      },
      subgraphs: { ...ir.subgraphs, [newSgKey]: newSg },
    });
    setSelectedNodeId(newNodeId);
    flash(`独立ブランチ '${newSgKey}' を追加しました。Add / Concat で合流させ、ダブルクリックで内部を編集できます。`);
  };

  return (
    <div className="editor-layout">
      {/* Left Rail: Tabbed Model Library (with Folders & Search) / Node Palette */}
      <aside className="editor-sidebar-left">
        <div className="seg-group" style={{ width: '100%' }}>
          <button
            id="editor-tab-models"
            type="button"
            className={`seg-btn ${leftTab === 'models' ? 'active' : ''}`}
            style={{ flex: 1 }}
            onClick={() => setLeftTab('models')}
          >
            モデル ({savedModels.length + presets.length})
          </button>
          <button
            id="editor-tab-palette"
            type="button"
            className={`seg-btn ${leftTab === 'palette' ? 'active' : ''}`}
            style={{ flex: 1 }}
            onClick={() => setLeftTab('palette')}
          >
            ノードパレット
          </button>
        </div>

        <datalist id="model-folder-suggestions">
          {modelFolders.map((f) => (
            <option key={f} value={f} />
          ))}
        </datalist>

        {leftTab === 'models' ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10, flex: 1, minHeight: 0 }}>
            {/* Current Model Identity & Save Controls */}
            <div className="model-meta-box">
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                <h2 className="section-title">編集中のモデル</h2>
                <span className={`sev-badge ${isDirty ? 'sev-warn' : 'sev-ok'}`} style={{ fontSize: 9.5, padding: '1px 5px' }}>
                  {isDirty ? '未保存' : '保存済'}
                </span>
              </div>
              <input
                id="input-model-name"
                type="text"
                className="input mono"
                style={{ fontSize: 11.5, padding: '4px 7px' }}
                value={ir.name}
                placeholder="モデル名..."
                onChange={(e) => onChangeIR({ ...ir, name: e.target.value }, { layoutOnly: true })}
              />
              <div style={{ display: 'grid', gridTemplateColumns: '1.35fr 1fr', gap: 5 }}>
                <input
                  type="text"
                  className="input"
                  style={{ fontSize: 10.5, padding: '3px 7px', color: 'var(--ink-secondary)' }}
                  value={ir.description}
                  placeholder="説明メモ..."
                  onChange={(e) => onChangeIR({ ...ir, description: e.target.value }, { layoutOnly: true })}
                />
                <input
                  id="input-model-folder"
                  type="text"
                  list="model-folder-suggestions"
                  className="input"
                  style={{ fontSize: 10.5, padding: '3px 7px' }}
                  value={currentModelFolder}
                  placeholder="フォルダ名..."
                  title="保存先フォルダ（空欄なら未分類）"
                  onChange={(e) => setCurrentModelFolder(e.target.value)}
                />
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr auto', gap: 4 }}>
                <button
                  id="btn-save-model"
                  type="button"
                  className="btn btn-sm btn-primary"
                  disabled={savingModel || !ir.name.trim()}
                  onClick={handleSaveCurrentModel}
                >
                  <Save size={11} />
                  {savingModel ? '保存中...' : '保存'}
                </button>
                <button
                  id="btn-new-model-wizard"
                  type="button"
                  className="btn btn-sm btn-teal"
                  onClick={() => {
                    setWizName(`custom-model-${savedModels.length + 1}`);
                    setWizDesc('カスタム構成の 64×32 全球気象モデル');
                    setModalMode('new_model');
                  }}
                >
                  <Sparkles size={11} />
                  新規作成
                </button>
                <button
                  id="btn-duplicate-model"
                  type="button"
                  className="btn btn-sm"
                  title="現在のモデルを複製して別名保存"
                  onClick={handleDuplicateCurrentModel}
                >
                  <CopyPlus size={11} />
                </button>
              </div>
            </div>

            {/* Search bar */}
            <div className="list-search-wrap">
              <Search size={12} className="list-search-icon" />
              <input
                type="text"
                className="input list-search-input"
                placeholder="モデル名・フォルダで検索..."
                value={modelSearch}
                onChange={(e) => setModelSearch(e.target.value)}
              />
              {modelSearch && (
                <button
                  type="button"
                  className="btn-icon-subtle"
                  title="検索クリア"
                  onClick={() => setModelSearch('')}
                >
                  <X size={11} />
                </button>
              )}
            </div>

            {/* Scrollable Saved Models (Grouped by Folder) + Collapsible Builtin Presets */}
            <div className="sidebar-scroll-list">
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 4 }}>
                <h2 className="section-title">
                  マイモデル（{groupedSavedModels.totalFiltered}/{savedModels.length}）
                </h2>
              </div>

              {savedModels.length === 0 ? (
                <div style={{ fontSize: 10.5, color: 'var(--ink-muted)', padding: '6px 8px', background: 'var(--bg-subtle)', border: '1px dashed var(--border)', borderRadius: 5 }}>
                  「保存」または「新規作成」で自分のモデルを登録できます。
                </div>
              ) : groupedSavedModels.totalFiltered === 0 ? (
                <div style={{ fontSize: 10.5, color: 'var(--ink-muted)', padding: '6px 8px' }}>
                  該当するモデルがありません。
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {groupedSavedModels.entries.map(([folderName, items]) => {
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
                            {items.map((rec) => {
                              const isEditingF = editingFolderId === rec.id;
                              const isConfirmDel = confirmDeleteModelId === rec.id;
                              return (
                                <div
                                  key={rec.id}
                                  className={`preset-btn saved-model-row ${ir.name === rec.ir.name ? 'active' : ''}`}
                                  style={{ flexDirection: 'column', alignItems: 'stretch', gap: 4 }}
                                >
                                  <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                                    <button
                                      type="button"
                                      className="saved-model-load"
                                      onClick={() => {
                                        onSelectPreset(cloneIR(rec.ir));
                                        setCurrentModelFolder(rec.folder ?? '');
                                        setActiveSubgraph(null);
                                        setSelectedNodeId(null);
                                        setSelectedEdgeId(null);
                                        setResetEpoch((v) => v + 1);
                                      }}
                                    >
                                      <strong>{rec.ir.name}</strong>
                                      <span>{(rec.ir.description || 'カスタムモデル').slice(0, 34)}</span>
                                    </button>
                                    <button
                                      type="button"
                                      className="btn-icon-subtle"
                                      title="フォルダ変更"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        setConfirmDeleteModelId(null);
                                        setEditingFolderId(isEditingF ? null : rec.id);
                                        setEditingFolderVal(rec.folder ?? '');
                                      }}
                                    >
                                      <Folder size={11} />
                                    </button>
                                    {isConfirmDel ? (
                                      <button
                                        type="button"
                                        className="btn btn-sm btn-danger"
                                        style={{ padding: '2px 5px', fontSize: 9.5 }}
                                        onClick={async (e) => {
                                          e.stopPropagation();
                                          setConfirmDeleteModelId(null);
                                          await onDeleteModel(rec.id);
                                          flash(`マイモデル '${rec.ir.name}' を削除しました。`);
                                        }}
                                      >
                                        削除
                                      </button>
                                    ) : (
                                      <button
                                        type="button"
                                        className="btn-icon-del"
                                        title="マイモデルを削除"
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          setEditingFolderId(null);
                                          setConfirmDeleteModelId(rec.id);
                                        }}
                                      >
                                        <Trash2 size={11} />
                                      </button>
                                    )}
                                  </div>

                                  {isEditingF && (
                                    <div
                                      style={{ display: 'flex', gap: 4, alignItems: 'center' }}
                                      onClick={(e) => e.stopPropagation()}
                                    >
                                      <input
                                        type="text"
                                        list="model-folder-suggestions"
                                        className="input"
                                        style={{ fontSize: 10.5, padding: '2px 6px', flex: 1 }}
                                        placeholder="フォルダ名（空欄で未分類）"
                                        value={editingFolderVal}
                                        autoFocus
                                        onChange={(e) => setEditingFolderVal(e.target.value)}
                                        onKeyDown={async (e) => {
                                          if (e.key === 'Enter') {
                                            await onPatchModel(rec.id, { folder: editingFolderVal.trim() });
                                            setEditingFolderId(null);
                                            flash(`'${rec.ir.name}' をフォルダ '${editingFolderVal.trim() || '未分類'}' へ移動しました。`);
                                          } else if (e.key === 'Escape') {
                                            setEditingFolderId(null);
                                          }
                                        }}
                                      />
                                      <button
                                        type="button"
                                        className="btn btn-sm btn-primary"
                                        style={{ padding: '2px 6px' }}
                                        title="フォルダを保存"
                                        onClick={async () => {
                                          await onPatchModel(rec.id, { folder: editingFolderVal.trim() });
                                          setEditingFolderId(null);
                                          flash(`'${rec.ir.name}' をフォルダ '${editingFolderVal.trim() || '未分類'}' へ移動しました。`);
                                        }}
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
                  })}
                </div>
              )}

              {/* Builtin Presets (collapsible) */}
              <div className="folder-group" style={{ marginTop: 10 }}>
                <button
                  type="button"
                  className="folder-header"
                  onClick={() => setShowPresets((s) => !s)}
                >
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                    {showPresets ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                    <span>組み込みプリセット</span>
                  </span>
                  <span className="folder-count">{presets.length}</span>
                </button>
                {showPresets && (
                  <div className="folder-items">
                    {presets.map((p) => (
                      <button
                        key={p.name}
                        id={`preset-${p.name}`}
                        type="button"
                        className={`preset-btn ${ir.name === p.name ? 'active' : ''}`}
                        onClick={() => {
                          onSelectPreset(cloneIR(p));
                          setCurrentModelFolder('');
                          setActiveSubgraph(null);
                          setSelectedNodeId(null);
                          setSelectedEdgeId(null);
                          setResetEpoch((v) => v + 1);
                        }}
                      >
                        <strong>{p.name}</strong>
                        <span>{p.description.slice(0, 38)}…</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        ) : (
          (() => {
            // Infer the active subgraph's input spatial domain (Grid, Tokens, or Mesh) for gentle palette guidance
            let activeSubgraphDomain: 'Grid' | 'Tokens' | 'Mesh' | null = null;
            if (effectiveSubgraph) {
              const sgShapes = validation.subgraph_node_shapes[effectiveSubgraph] ?? {};
              const inpNode = ir.subgraphs[effectiveSubgraph]?.nodes.find((n) => n.op === 'Input');
              const inpDom = inpNode ? sgShapes[inpNode.id]?.out?.domain : undefined;
              if (inpDom === 'Grid' || inpDom === 'Tokens' || inpDom === 'Mesh') {
                activeSubgraphDomain = inpDom;
              } else {
                const declared = ir.subgraphs[effectiveSubgraph]?.domain;
                if (declared === 'Grid' || declared === 'Tokens' || declared === 'Mesh') {
                  activeSubgraphDomain = declared;
                }
              }
            }
            return (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10, flex: 1, minHeight: 0, overflowY: 'auto' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 4 }}>
                  <h2 className="section-title">ノードパレット</h2>
                  {effectiveSubgraph ? (
                    activeSubgraphDomain ? (
                      <span
                        className={`domain-chip domain-${activeSubgraphDomain}`}
                        title={`現在開いているサブグラフ '${effectiveSubgraph}' の入力型`}
                      >
                        <span className={`domain-glyph domain-glyph-${activeSubgraphDomain}`} />
                        {activeSubgraphDomain} 領域
                      </span>
                    ) : (
                      <span style={{ fontSize: 10, color: 'var(--ink-muted)' }}>{effectiveSubgraph}</span>
                    )
                  ) : (
                    <span style={{ fontSize: 10, color: 'var(--ink-muted)' }}>Macro レベル</span>
                  )}
                </div>
                {!effectiveSubgraph && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
                    <button
                      id="btn-add-macro-block"
                      type="button"
                      className="palette-btn"
                      onClick={handleAddMacroBlock}
                      title="新しいサブグラフ（RepeatBlock）を既存 Processor 直後の Macro 経路に挿入します"
                    >
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                        <Plus size={11} />
                        新規 Processor ブロック挿入
                      </span>
                      <span className="domain-chip domain-Any">Macro</span>
                    </button>
                    <button
                      id="btn-add-macro-branch"
                      type="button"
                      className="palette-btn"
                      onClick={handleAddMacroBranchSubgraph}
                      title="独立した Subgraph（並列ブランチ用）を追加します。Macro エッジ選択中なら途中に割り込み挿入します"
                    >
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                        <Plus size={11} />
                        新規ブランチ Subgraph 追加
                      </span>
                      <span className="domain-chip domain-Grid">Sub</span>
                    </button>
                  </div>
                )}
                {selectedEdge && (() => {
                  const sLabel = currentGraph.nodes.find((n) => n.id === selectedEdge.source)?.label ?? selectedEdge.source;
                  const tLabel = currentGraph.nodes.find((n) => n.id === selectedEdge.target)?.label ?? selectedEdge.target;
                  return (
                    <div
                      id="palette-splice-banner"
                      style={{
                        padding: '6px 8px',
                        borderRadius: 'var(--radius-sm)',
                        background: 'var(--dom-grid-bg)',
                        border: '1px solid var(--dom-grid-border)',
                        fontSize: 10.5,
                        color: 'var(--dom-grid)',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 3,
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 4 }}>
                        <strong>割り込み挿入モード</strong>
                        <button
                          type="button"
                          className="btn btn-sm btn-ghost"
                          style={{ padding: '0 4px', fontSize: 10 }}
                          onClick={() => setSelectedEdgeId(null)}
                        >
                          解除
                        </button>
                      </div>
                      <span className="mono" style={{ fontSize: 10, color: 'var(--ink-primary)' }}>
                        {sLabel} → [新ノード] → {tLabel}
                      </span>
                    </div>
                  );
                })()}
                {PALETTE_CATEGORIES.map((cat) => {
                  const ops = Object.values(NODE_CATALOG).filter(
                    (m) => m.category === cat && m.allowInSubgraph
                  );
                  if (ops.length === 0) return null;
                  return (
                    <div key={cat} className="palette-group">
                      <span style={{ fontSize: 10.5, fontWeight: 600, color: 'var(--ink-secondary)' }}>
                        {cat === '空間変換' ? '空間変換（Grid ⇄ Tokens / Mesh / 解像度）' : cat}
                      </span>
                      {ops.map((m) => {
                        const { inDomain, outDomain } = getOpDomains(m.op);
                        const isConv = inDomain !== outDomain && inDomain !== 'Any' && outDomain !== 'Any';
                        const multiDoms = m.acceptDomains && m.acceptDomains.length > 1 ? m.acceptDomains : null;
                        const isCrossDomain = Boolean(
                          activeSubgraphDomain && !opAcceptsDomain(m.op, activeSubgraphDomain)
                        );
                        const crossHint = isCrossDomain
                          ? `\n※ 現在のサブグラフ入力は ${activeSubgraphDomain} です。${
                              multiDoms
                                ? '手前に PatchEmbed / Grid→Tokens または Grid→Mesh'
                                : inDomain === 'Tokens'
                                  ? '手前に PatchEmbed または Grid→Tokens'
                                  : inDomain === 'Mesh'
                                    ? '手前に Grid→Mesh (GridToMesh)'
                                    : activeSubgraphDomain === 'Mesh'
                                      ? '手前に Mesh→Grid (MeshToGrid)'
                                      : '手前に Unpatchify または Tokens→Grid'
                            } を挟むと接続できます。`
                          : '';
                        return (
                          <button
                            key={m.op}
                            type="button"
                            className={`palette-btn ${isCrossDomain ? 'is-cross-domain' : ''}`}
                            title={`${m.description}${crossHint}`}
                            onClick={() => handleAddNode(m.op)}
                          >
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                              <Plus size={11} />
                              {m.shortLabel}
                            </span>
                            {isConv ? (
                              <span className="domain-transition">
                                <span className={`domain-glyph domain-glyph-${inDomain}`} />
                                <span style={{ color: `var(--dom-${inDomain.toLowerCase()})` }}>
                                  {inDomain === 'Tokens' ? 'Tok' : inDomain}
                                </span>
                                <span style={{ color: 'var(--ink-muted)' }}>→</span>
                                <span className={`domain-glyph domain-glyph-${outDomain}`} />
                                <span style={{ color: `var(--dom-${outDomain.toLowerCase()})` }}>
                                  {outDomain === 'Tokens' ? 'Tok' : outDomain}
                                </span>
                              </span>
                            ) : multiDoms ? (
                              <span className="domain-transition" title={`${multiDoms.join(' / ')} 両対応`}>
                                {multiDoms.map((dom, idx) => (
                                  <span key={dom} style={{ display: 'inline-flex', alignItems: 'center', gap: 2 }}>
                                    {idx > 0 && <span style={{ color: 'var(--ink-muted)' }}>/</span>}
                                    <span className={`domain-glyph domain-glyph-${dom}`} />
                                    <span style={{ color: `var(--dom-${dom.toLowerCase()})` }}>
                                      {dom === 'Tokens' ? 'Tok' : dom}
                                    </span>
                                  </span>
                                ))}
                              </span>
                            ) : (
                              <span className={`domain-chip domain-${inDomain}`}>
                                <span className={`domain-glyph domain-glyph-${inDomain}`} />
                                {inDomain === 'Any' ? '共通' : inDomain}
                              </span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                  );
                })}
              </div>
            );
          })()
        )}
      </aside>

      {/* Center: Toolbar + React Flow Drafting Canvas */}
      <main className="editor-center">
        <div className="editor-toolbar">
          <div className="breadcrumb">
            {effectiveSubgraph && (
              <button
                id="btn-back-macro"
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setActiveSubgraph(null);
                  setSelectedNodeId(null);
                  setSelectedEdgeId(null);
                }}
              >
                <ArrowLeft size={12} />
                上へ戻る
              </button>
            )}
            <button
              type="button"
              className={`crumb-btn ${!effectiveSubgraph ? 'active' : ''}`}
              onClick={() => {
                setActiveSubgraph(null);
                setSelectedNodeId(null);
              }}
            >
              Macro EPD
            </button>
            {effectiveSubgraph && (
              <>
                <ChevronRight size={13} style={{ color: 'var(--ink-muted)' }} />
                <button type="button" className="crumb-btn active">
                  {effectiveSubgraph}
                </button>
              </>
            )}
          </div>

          <div className="toolbar-actions">
            {onUndo && (
              <button
                id="btn-editor-undo"
                type="button"
                className="btn btn-sm"
                disabled={!canUndo}
                title="元に戻す (Ctrl+Z)"
                aria-label="元に戻す"
                onClick={() => {
                  onUndo();
                  flash('1つ前の状態に戻しました (Undo)');
                }}
              >
                <Undo2 size={12} />
              </button>
            )}
            {onRedo && (
              <button
                id="btn-editor-redo"
                type="button"
                className="btn btn-sm"
                disabled={!canRedo}
                title="やり直す (Ctrl+Y / Ctrl+Shift+Z)"
                aria-label="やり直す"
                onClick={() => {
                  onRedo();
                  flash('操作をやり直しました (Redo)');
                }}
              >
                <Redo2 size={12} />
              </button>
            )}
            <button
              id="btn-toggle-ln"
              type="button"
              className="btn btn-sm"
              title="LayerNorm の位置を Pre-LN と Post-LN で自動切替"
              onClick={handleToggleLN}
            >
              <ArrowLeftRight size={12} />
              Pre-LN ⇄ Post-LN
            </button>
            {selectedNode?.op === 'RepeatBlock' && (
              <button id="btn-unroll" type="button" className="btn btn-sm" onClick={handleUnroll}>
                <UnfoldHorizontal size={12} />
                Repeat 展開
              </button>
            )}
            <button
              id="btn-auto-layout"
              type="button"
              className="btn btn-sm"
              onClick={() => {
                updateCurrentGraph(autoLayoutGraph, { layoutOnly: true });
                window.requestAnimationFrame(() => {
                  void fitView({ padding: 0.14, duration: 180 });
                });
              }}
            >
              <LayoutGrid size={12} />
              自動整列
            </button>
            <button type="button" className="btn btn-sm" onClick={handleExportJson}>
              <FileJson size={12} />
              JSON
            </button>
            <button type="button" className="btn btn-sm" onClick={() => fileInputRef.current?.click()}>
              <Upload size={12} />
              読込
            </button>
            <input ref={fileInputRef} type="file" accept=".json" style={{ display: 'none' }} onChange={handleImportJson} />
            <button id="btn-export-pytorch" type="button" className="btn btn-sm btn-primary" onClick={handleExportCode}>
              <Code2 size={12} />
              PyTorch .py 出力
            </button>
          </div>
        </div>

        <div className="flow-canvas-wrap">
          <ReactFlow
            key={graphKey}
            nodes={rfNodes}
            edges={rfEdges}
            nodeTypes={NODE_TYPES}
            onNodesChange={onNodesChange}
            onNodeDragStop={onNodeDragStop}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            onPaneClick={handlePaneClick}
            onlyRenderVisibleElements={false}
            fitView
            minZoom={0.2}
            maxZoom={1.8}
            fitViewOptions={FIT_VIEW_OPTIONS}
            deleteKeyCode={DELETE_KEY_CODE}
            style={FLOW_STYLE}
          >
            <Controls position="bottom-right" showInteractive={false} />
            <MiniMap
              position="top-right"
              style={MINIMAP_STYLE}
              maskColor="rgba(238, 242, 246, 0.72)"
              nodeColor={miniMapNodeColor}
            />
          </ReactFlow>

          {showDomainGuide && (
            <div className="domain-guide-popover" role="dialog" aria-label="テンソル型のしくみ">
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <strong style={{ fontSize: 12 }}>テンソル型のしくみ（3 種類 ＋ Channel-Last 統一）</strong>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  style={{ padding: 2 }}
                  onClick={() => setShowDomainGuide(false)}
                  aria-label="閉じる"
                >
                  <X size={13} />
                </button>
              </div>
              <p style={{ margin: 0, fontSize: 11, color: 'var(--ink-secondary)', lineHeight: 1.5 }}>
                複雑な軸入れ替え (permute) を不要にするため、モデル内のテンソルは{' '}
                <strong>2D 格子 (Grid)</strong>・<strong>1D トークン列 (Tokens)</strong>・
                <strong>球面正二十面体メッシュ (Mesh)</strong> の 3 型（末尾は常にチャネル{' '}
                <code className="mono">D</code>）に統一しています。入口 (<code>WeatherInput</code>) と出口 (
                <code>ForecastHead</code>) は常に <strong>Grid</strong> です。
              </p>
              <div className="domain-guide-grid">
                <div className="domain-guide-card is-grid">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontWeight: 700, color: 'var(--dom-grid)' }}>
                    <span className="domain-glyph domain-glyph-Grid" />
                    <span>Grid（青・実線・四角）</span>
                  </div>
                  <div className="mono" style={{ fontSize: 10, color: 'var(--dom-grid)' }}>[B, Lat, Lon, D]</div>
                  <div style={{ fontSize: 10.5, color: 'var(--ink-secondary)', lineHeight: 1.4 }}>
                    緯度経度 2D 格子。<code>CircularConv2d</code> / <code>SpectralConv2d</code> /{' '}
                    <code>GridDownsample</code> / <code>GridUpsample</code> が動作します。
                  </div>
                </div>
                <div className="domain-guide-card is-tokens">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontWeight: 700, color: 'var(--dom-tokens)' }}>
                    <span className="domain-glyph domain-glyph-Tokens" />
                    <span>Tokens（橙・破線・丸）</span>
                  </div>
                  <div className="mono" style={{ fontSize: 10, color: 'var(--dom-tokens)' }}>[B, N, D]</div>
                  <div style={{ fontSize: 10.5, color: 'var(--ink-secondary)', lineHeight: 1.4 }}>
                    1D パッチ列。<code>MultiHeadSelfAttention</code>（ViT / Transformer 系）が動作します。
                  </div>
                </div>
                <div className="domain-guide-card is-mesh">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontWeight: 700, color: 'var(--dom-mesh)' }}>
                    <span className="domain-glyph domain-glyph-Mesh" />
                    <span>Mesh（青緑・点線・六角）</span>
                  </div>
                  <div className="mono" style={{ fontSize: 10, color: 'var(--dom-mesh)' }}>[B, V, D]</div>
                  <div style={{ fontSize: 10.5, color: 'var(--ink-secondary)', lineHeight: 1.4 }}>
                    正二十面体マルチメッシュ。<code>MeshGraphConv</code>（GraphCast 系 GNN）や{' '}
                    <code>MultiHeadSelfAttention</code>（AIFS 系）が動作します。
                  </div>
                </div>
              </div>
              <div className="domain-guide-card" style={{ gap: 5 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontWeight: 700, fontSize: 11 }}>
                  <span className="domain-glyph domain-glyph-Any" />
                  <span>共通 (Any・ひし形) と 橋渡しノード</span>
                </div>
                <div style={{ fontSize: 10.5, color: 'var(--ink-secondary)', lineHeight: 1.45 }}>
                  <div>
                    ・<strong>共通層 (◆)</strong>: <code>Linear</code> / <code>MLP</code> / <code>LayerNorm</code> /{' '}
                    <code>RMSNorm</code> / <code>GroupNorm</code> / <code>Activation</code> / <code>Dropout</code> /{' '}
                    <code>Add</code> / <code>Concat</code> は Grid・Tokens・Mesh すべてでそのまま使えます。
                  </div>
                  <div style={{ marginTop: 3 }}>
                    ・<strong>Grid ⇄ Tokens (■⇄●)</strong>: <code>PatchEmbed</code> / <code>Unpatchify</code>（パッチ）、
                    <code>Grid→Tokens</code> / <code>Tokens→Grid</code>（Reshape）
                  </div>
                  <div>
                    ・<strong>Grid ⇄ Mesh (■⇄⬢)</strong>: <code>Grid→Mesh</code>（球面正二十面体へ射影） /{' '}
                    <code>Mesh→Grid</code>（緯度経度格子へ復元）
                  </div>
                </div>
              </div>
            </div>
          )}

          <div className="canvas-hint-strip">
            {notice ? (
              <span style={{ color: 'var(--dom-grid)', fontWeight: 600 }}>{notice}</span>
            ) : (
              <>
                <div className="domain-legend-items">
                  <span className="domain-legend-item" title="2D 緯度経度格子 [B, Lat, Lon, D]">
                    <span className="domain-glyph domain-glyph-Grid" />
                    <span className="domain-legend-line domain-legend-line-Grid" />
                    <strong style={{ color: 'var(--dom-grid)' }}>Grid</strong>
                    <span className="mono" style={{ fontSize: 9.5, color: 'var(--ink-muted)' }}>[B,H,W,D]</span>
                  </span>
                  <span className="domain-legend-item" title="1D トークン列 [B, N, D]">
                    <span className="domain-glyph domain-glyph-Tokens" />
                    <span className="domain-legend-line domain-legend-line-Tokens" />
                    <strong style={{ color: 'var(--dom-tokens)' }}>Tokens</strong>
                    <span className="mono" style={{ fontSize: 9.5, color: 'var(--ink-muted)' }}>[B,N,D]</span>
                  </span>
                  <span className="domain-legend-item" title="球面正二十面体メッシュ [B, V, D]">
                    <span className="domain-glyph domain-glyph-Mesh" />
                    <span className="domain-legend-line domain-legend-line-Mesh" />
                    <strong style={{ color: 'var(--dom-mesh)' }}>Mesh</strong>
                    <span className="mono" style={{ fontSize: 9.5, color: 'var(--ink-muted)' }}>[B,V,D]</span>
                  </span>
                  <span className="domain-legend-item" title="Grid / Tokens / Mesh すべてでそのまま動作">
                    <span className="domain-glyph domain-glyph-Any" />
                    <span>共通</span>
                  </span>
                  <span style={{ color: 'var(--ink-muted)', fontSize: 10.5 }}>
                    {effectiveSubgraph ? '· ドラッグ配線 / Delete切断' : '· Wクリックで内部編集 · ドラッグ配線 / Delete切断'}
                  </span>
                </div>
                <button
                  id="btn-domain-guide"
                  type="button"
                  className={`domain-guide-btn ${showDomainGuide ? 'active' : ''}`}
                  onClick={() => setShowDomainGuide((v) => !v)}
                >
                  <HelpCircle size={12} />
                  型のしくみ
                </button>
              </>
            )}
          </div>
        </div>
      </main>

      {/* Right Rail: Inspector & Dry-Run Diagnostics */}
      <aside className="editor-sidebar-right">
        <div>
          <h2 className="section-title" style={{ marginBottom: 8 }}>インスペクタ</h2>
          {selectedNode ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div>
                  <strong style={{ fontSize: 12.5 }}>{selectedNode.label ?? selectedNode.op}</strong>
                  <div className="mono" style={{ fontSize: 10.5, color: 'var(--ink-muted)' }}>
                    {selectedNode.op} · id={selectedNode.id}
                  </div>
                </div>
                {!['WeatherInput', 'ForecastHead', 'Input', 'Output'].includes(selectedNode.op) && (
                  <button type="button" className="btn btn-sm btn-danger" onClick={handleDeleteSelected} title="ノード削除">
                    <Trash2 size={12} />
                  </button>
                )}
              </div>

              {(() => {
                const { inDomain, outDomain } = getOpDomains(selectedNode.op);
                const nodeShapes = effectiveSubgraph
                  ? validation.subgraph_node_shapes[effectiveSubgraph] ?? {}
                  : validation.macro_node_shapes;
                const shMap = nodeShapes[selectedNode.id] ?? {};
                const outSh = shMap.out ?? shMap.x ?? Object.values(shMap)[0];
                const isConv = inDomain !== outDomain && inDomain !== 'Any' && outDomain !== 'Any';
                const acceptDoms = NODE_CATALOG[selectedNode.op]?.acceptDomains;
                const multiDoms = acceptDoms && acceptDoms.length > 1 ? acceptDoms : null;
                return (
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 6,
                      padding: '4px 7px',
                      borderRadius: 'var(--radius-sm)',
                      background: 'var(--bg-subtle)',
                      border: '1px solid var(--border)',
                      fontSize: 10.5,
                    }}
                  >
                    <span style={{ color: 'var(--ink-muted)' }}>空間型</span>
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                      {isConv ? (
                        <span className="domain-transition">
                          <span className={`domain-glyph domain-glyph-${inDomain}`} />
                          <span style={{ color: `var(--dom-${inDomain.toLowerCase()})` }}>{inDomain}</span>
                          <span style={{ color: 'var(--ink-muted)' }}>→</span>
                          <span className={`domain-glyph domain-glyph-${outDomain}`} />
                          <span style={{ color: `var(--dom-${outDomain.toLowerCase()})` }}>{outDomain}</span>
                        </span>
                      ) : multiDoms && !outSh?.domain ? (
                        <span className="domain-transition" title={`${multiDoms.join(' / ')} 両対応`}>
                          {multiDoms.map((dom, idx) => (
                            <span key={dom} style={{ display: 'inline-flex', alignItems: 'center', gap: 2 }}>
                              {idx > 0 && <span style={{ color: 'var(--ink-muted)' }}>/</span>}
                              <span className={`domain-glyph domain-glyph-${dom}`} />
                              <span style={{ color: `var(--dom-${dom.toLowerCase()})` }}>{dom}</span>
                            </span>
                          ))}
                        </span>
                      ) : (
                        <span className={`domain-chip domain-${outSh?.domain ?? outDomain}`}>
                          <span className={`domain-glyph domain-glyph-${outSh?.domain ?? outDomain}`} />
                          {inDomain === 'Any' && outDomain === 'Any'
                            ? outSh?.domain
                              ? `共通 (${outSh.domain})`
                              : '共通 (Any)'
                            : (outSh?.domain ?? outDomain)}
                        </span>
                      )}
                      {outSh?.label && (
                        <span className="mono" style={{ fontSize: 10, color: 'var(--ink-secondary)' }}>
                          {outSh.label}
                        </span>
                      )}
                    </span>
                  </div>
                );
              })()}

              {(selectedNode.op === 'Subgraph' || selectedNode.op === 'RepeatBlock') &&
                typeof selectedNode.params.ref === 'string' &&
                ir.subgraphs[selectedNode.params.ref] && (
                  <button
                    id="btn-inspector-drill"
                    type="button"
                    className="btn btn-sm btn-teal"
                    onClick={() => handleDrillDown(String(selectedNode.params.ref))}
                  >
                    内部 DAG を開く（{selectedNode.params.ref}）
                  </button>
                )}

              {(NODE_CATALOG[selectedNode.op]?.paramFields ?? []).map((f) => {
                const val = selectedNode.params[f.key] ?? '';
                const pTip = PARAM_TIPS[f.key];
                const fieldLabel = pTip ? (
                  <TermTip title={pTip.title} tip={pTip.tip} align="right">
                    {f.label}
                  </TermTip>
                ) : (
                  f.label
                );
                if (f.type === 'select') {
                  return (
                    <div key={f.key} className="field">
                      <label className="field-label">{fieldLabel}</label>
                      <select
                        className="select"
                        value={String(val)}
                        onChange={(e) => {
                          const raw = e.target.value;
                          const num = Number(raw);
                          handleUpdateParam(f.key, Number.isFinite(num) && raw !== '' && typeof val === 'number' ? num : raw);
                        }}
                      >
                        {f.options?.map((opt) => (
                          <option key={String(opt.value)} value={String(opt.value)}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </div>
                  );
                }
                if (f.type === 'boolean') {
                  return (
                    <label key={f.key} className={`checkbox-row ${val ? 'checked' : ''}`}>
                      <span style={{ fontSize: 11.5 }}>{fieldLabel}</span>
                      <input
                        type="checkbox"
                        checked={Boolean(val)}
                        onChange={(e) => handleUpdateParam(f.key, e.target.checked)}
                      />
                    </label>
                  );
                }
                return (
                  <div key={f.key} className="field">
                    <label className="field-label">{fieldLabel}</label>
                    <input
                      type="number"
                      className="input mono"
                      min={f.min}
                      max={f.max}
                      step={f.step ?? 1}
                      value={Number(val)}
                      onChange={(e) => handleUpdateParam(f.key, Number(e.target.value))}
                    />
                  </div>
                );
              })}

              <div className="diag-card">
                <strong>役割</strong>
                <p>{NODE_CATALOG[selectedNode.op]?.description ?? 'カスタム演算ノード'}</p>
              </div>
            </div>
          ) : selectedEdge ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div className="diag-card">
                <strong>選択エッジ</strong>
                <p className="mono">
                  {selectedEdge.source}.{selectedEdge.source_handle} → {selectedEdge.target}.{selectedEdge.target_handle}
                </p>
              </div>
              <div className="diag-card ok" style={{ gap: 5 }}>
                <strong>途中にノードを割り込み挿入できます</strong>
                <p>左の「ノードパレット」からノードをクリックすると、この配線の途中に自動で接続されます。</p>
                {leftTab !== 'palette' && (
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    style={{ alignSelf: 'flex-start' }}
                    onClick={() => setLeftTab('palette')}
                  >
                    <Plus size={11} />
                    ノードパレットを開く
                  </button>
                )}
              </div>
              <button type="button" className="btn btn-sm btn-danger" onClick={handleDeleteSelected}>
                <Trash2 size={12} />
                この配線を切断
              </button>
            </div>
          ) : (
            <div className="diag-card">
              <strong>ノードまたはエッジを選択</strong>
              <p>パラメータ編集・残差経路の切断・Repeat 展開ができます。</p>
            </div>
          )}
        </div>

        <hr style={{ border: 'none', borderTop: '1px solid var(--border)', margin: 0 }} />

        {/* Dry-Run Structural Diagnostics */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <h2 className="section-title">Dry-Run 構造診断</h2>
              <span className="domain-chip domain-Grid mono" style={{ fontSize: 9.5 }}>
                {getResolutionSpec(dataset.resolution).shortLabel}
              </span>
            </div>
            <span className={`sev-badge ${validation.valid ? 'sev-ok' : 'sev-error'}`}>
              {validation.valid ? '検証 OK' : `エラー ${validation.errors.length}`}
            </span>
          </div>

          <div className="diag-metrics-grid">
            <div className="diag-metric">
              <span>
                <TermTip
                  title="総パラメータ数"
                  tip="学習される重み・バイアスの合計数。1M 未満なら軽量モデルで CPU や Colab T4 でも高速に学習できます。"
                  align="right"
                >
                  総パラメータ数
                </TermTip>
              </span>
              <strong>{fmtParams(validation.total_params)}</strong>
            </div>
            {(() => {
              const bs = validation.estimated_vram_batch_size ?? 32;
              const budget = validation.vram_budget_gb ?? 15.0;
              const detected = Boolean(validation.vram_budget_detected);
              const kMax = validation.estimated_max_rollout_steps ?? 1;
              const rollVram = validation.estimated_rollout_vram_gb ?? validation.estimated_vram_gb;
              const rollMinVram = validation.estimated_rollout_min_vram_gb ?? validation.estimated_vram_gb;
              const hasImpossible = validation.warnings.some((w) => w.code === 'VRAM_ROLLOUT_IMPOSSIBLE');
              const hasHigh = validation.warnings.some((w) => w.code === 'HIGH_VRAM_RISK');
              const hasRollWarn = validation.warnings.some((w) => w.code === 'ROLLOUT_VRAM_CAUTION');
              const vramColor =
                hasImpossible || hasHigh
                  ? 'var(--crimson)'
                  : hasRollWarn
                    ? 'var(--amber)'
                    : undefined;
              const budgetSrc = detected
                ? `実機 GPU (${health.gpu_name ?? 'CUDA'}): ${budget.toFixed(1)} GB`
                : `GPU 未検出のため Colab T4 相当 (${budget.toFixed(1)} GB) 基準`;
              const rollNote =
                kMax > 1
                  ? ` / 最大 ${kMax}-step Rollout 時: 約 ${rollVram.toFixed(1)} GB（B=1 最小: 約 ${rollMinVram.toFixed(1)} GB）`
                  : '';
              return (
                <div className="diag-metric">
                  <span>
                    <TermTip
                      title={`推定 VRAM (AMP / B=${bs})`}
                      tip={`Train タブ設定の batch_size=${bs}・1-step 学習時の GPU メモリ目安（Attention の O(N²) バッファ含む）。${budgetSrc}${rollNote}。`}
                      align="right"
                    >
                      推定 VRAM (B={bs})
                    </TermTip>
                  </span>
                  <strong style={vramColor ? { color: vramColor } : undefined}>
                    {validation.estimated_vram_gb.toFixed(2)} / {budget.toFixed(1)} GB
                  </strong>
                </div>
              );
            })()}
            <div className="diag-metric">
              <span>T4 1エポック目安</span>
              <strong>{validation.estimated_t4_epoch_sec.toFixed(1)} 秒</strong>
            </div>
            <div className="diag-metric">
              <span>
                <TermTip
                  title="LayerNorm 構成 (Pre-LN / Post-LN)"
                  tip="Pre-LN は残差ブランチの直前に正規化を置く安定構成。Post-LN は残差加算の後ろに置く構成で、層が深いと初期勾配が不安定になりやすい特徴があります。"
                  align="right"
                >
                  LN 構成
                </TermTip>
              </span>
              <strong style={{ textTransform: 'uppercase' }}>{validation.ln_style}</strong>
            </div>
          </div>

          {health.torch_available && (
            <button
              id="btn-torch-dry-run"
              type="button"
              className="btn btn-sm"
              disabled={!validation.valid || dryRunning}
              onClick={async () => {
                setDryRunning(true);
                const r = await dryRunRemote(ir, dataset);
                setDryRunResult(r);
                setDryRunning(false);
              }}
            >
              <FlaskConical size={12} />
              {dryRunning ? 'Dry-Run 検証中...' : 'Dry-Run 検証（順伝播+勾配）'}
            </button>
          )}

          {dryRunResult?.torch_verified && (
            <div className={`diag-card ${dryRunResult.has_nan ? 'error' : 'ok'}`}>
              <strong>Dry-Run OK（NaN なし）</strong>
              <p className="mono" style={{ fontSize: 10 }}>
                実パラメータ: {dryRunResult.actual_params?.toLocaleString()} · Out: [{dryRunResult.output_shape?.join(', ')}]
                <br />
                勾配ノルム:{' '}
                {Object.entries(dryRunResult.module_grad_norms ?? {})
                  .map(([k, v]) => `${k}=${v}`)
                  .join(' · ')}
              </p>
            </div>
          )}

          {validation.errors.map((err, i) => (
            <div key={`e-${i}`} className="diag-card error">
              <strong>形状・接続エラー</strong>
              <p>{err}</p>
            </div>
          ))}

          {validation.warnings.map((w, i) => {
            const isPatchWarn = w.code === 'VIT_TOKEN_EXPLOSION' || w.code === 'VIT_PATCH_RECOMMEND';
            const recPs = getResolutionSpec(dataset.resolution).recommendedPatchSize;
            return (
              <div key={`w-${i}`} className={`diag-card ${w.severity}`}>
                <strong>{w.title}</strong>
                <p>{w.message}</p>
                {isPatchWarn && (
                  <button
                    id="btn-apply-rec-patch"
                    type="button"
                    className="btn btn-sm btn-primary"
                    style={{ marginTop: 6, alignSelf: 'flex-start' }}
                    onClick={() => {
                      onChangeIR(applyRecommendedPatchSize(ir, recPs));
                      flash(`PatchEmbed / Unpatchify の patch_size を推奨値 ${recPs}×${recPs} に更新しました。`);
                    }}
                  >
                    推奨 patch_size ({recPs}×{recPs}) を自動適用
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </aside>

      {/* PyTorch / JSON Export Modal */}
      {(modalMode === 'code' || modalMode === 'json') && (
        <div className="modal-backdrop" onClick={() => setModalMode('none')}>
          <div className="modal-box" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <h3>{modalMode === 'code' ? `Pure PyTorch コード出力 (${codeFilename})` : `Model IR JSON (${codeFilename})`}</h3>
              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    navigator.clipboard?.writeText(codeContent);
                    setCopied(true);
                  }}
                >
                  <Copy size={12} />
                  {copied ? 'コピー済' : 'コピー'}
                </button>
                <button type="button" className="btn btn-sm btn-primary" onClick={handleDownloadModal}>
                  <Download size={12} />
                  ダウンロード
                </button>
                <button id="btn-close-modal" type="button" className="btn btn-sm btn-ghost" onClick={() => setModalMode('none')}>
                  <X size={15} />
                </button>
              </div>
            </div>
            <pre className="code-pre">{codeContent}</pre>
          </div>
        </div>
      )}

      {/* New Model Wizard Modal */}
      {modalMode === 'new_model' && (
        <div className="modal-backdrop" onClick={() => setModalMode('none')}>
          <div className="modal-box" style={{ maxWidth: 520, maxHeight: '85vh' }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <h3>新規カスタムモデルを作成</h3>
              <button type="button" className="btn btn-sm btn-ghost" onClick={() => setModalMode('none')}>
                <X size={15} />
              </button>
            </div>
            <div style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12, overflowY: 'auto' }}>
              <div className="field">
                <label className="field-label">モデル名（保存名）</label>
                <input
                  id="wiz-model-name"
                  type="text"
                  className="input mono"
                  value={wizName}
                  onChange={(e) => setWizName(e.target.value)}
                />
              </div>
              <div className="field">
                <label className="field-label">説明メモ</label>
                <input
                  type="text"
                  className="input"
                  value={wizDesc}
                  onChange={(e) => setWizDesc(e.target.value)}
                />
              </div>
              <div className="field">
                <label className="field-label">ベース骨格（スターターテンプレート）</label>
                <select
                  id="wiz-skeleton"
                  className="select"
                  value={wizSkeleton}
                  onChange={(e) => setWizSkeleton(e.target.value as ModelSkeletonKind)}
                >
                  <option value="minimal_grid">最小 Grid EPD（シンプルな残差ブロックから自作）</option>
                  <option value="grid_cnn">UNet型（球面 CircularConv2d + U-Net 骨格）</option>
                  <option value="token_vit">ViT型（PatchEmbed + Self-Attention 骨格）</option>
                  <option value="mesh_gnn">GNN型（球面正二十面体マルチメッシュ GNN 骨格）</option>
                  <option value="spectral_afno">AFNO型（2D FFT スペクトル混合 骨格）</option>
                  <option value="clone_current">現在編集中のモデルをそのまま複製</option>
                </select>
              </div>
              {wizSkeleton !== 'clone_current' && (
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 10 }}>
                  <div className="field">
                    <label className="field-label">隠れ次元 D</label>
                    <input
                      type="number"
                      className="input mono"
                      min={16}
                      max={256}
                      step={16}
                      value={wizDim}
                      onChange={(e) => setWizDim(Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <label className="field-label">Processor 層数</label>
                    <input
                      type="number"
                      className="input mono"
                      min={1}
                      max={12}
                      value={wizRepeat}
                      onChange={(e) => setWizRepeat(Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <label className="field-label">出力方式</label>
                    <select
                      className="select"
                      value={wizHead}
                      onChange={(e) => setWizHead(e.target.value as 'residual' | 'direct')}
                    >
                      <option value="residual">Residual（差分 Δ）</option>
                      <option value="direct">Direct（直接予測）</option>
                    </select>
                  </div>
                </div>
              )}
              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 6 }}>
                <button type="button" className="btn btn-sm" onClick={() => setModalMode('none')}>
                  キャンセル
                </button>
                <button
                  id="btn-wiz-create"
                  type="button"
                  className="btn btn-sm btn-primary"
                  disabled={!wizName.trim()}
                  onClick={handleCreateFromWizard}
                >
                  <Sparkles size={12} />
                  作成してマイモデルへ保存
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export function ModelEditor(props: ModelEditorProps) {
  return (
    <ReactFlowProvider>
      <ModelEditorInner {...props} />
    </ReactFlowProvider>
  );
}
