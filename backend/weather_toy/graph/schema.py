"""Unified DAG IR schema, Channel-Last shape inference, and dry-run diagnostics."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any, Literal

from pydantic import BaseModel, Field

SpatialDomain = Literal["Grid", "Tokens", "Mesh", "Spectral"]
DiagnosticSeverity = Literal["ok", "info", "warn", "error"]
GradHealth = Literal["ok", "warn", "error"]
ResolutionKey = Literal["64x32", "128x64", "240x121"]

LAT_SIZE = 32
LON_SIZE = 64

VARIABLE_ORDER = ["Z500", "T850", "U500", "V500", "MSLP"]

WB2_ZARR_URI = (
    "gs://weatherbench2/datasets/era5/"
    "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
)

RESOLUTION_SPECS: dict[str, dict[str, Any]] = {
    "64x32": {
        "key": "64x32",
        "label": "64×32 (5.625°)",
        "short_label": "64×32",
        "deg": 5.625,
        "lat_size": 32,
        "lon_size": 64,
        "has_poles": False,
        "recommended_patch_size": 2,
        "zarr_uri": (
            "gs://weatherbench2/datasets/era5/"
            "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
        ),
        "clim_uri": (
            "gs://weatherbench2/datasets/era5-hourly-climatology/"
            "1990-2019_6h_64x32_equiangular_conservative.zarr"
        ),
        "derived_from": None,
        "note": "超軽量・教育向け（最速。CPU / Colab で秒速学習）",
    },
    "128x64": {
        "key": "128x64",
        "label": "128×64 (2.8125°)",
        "short_label": "128×64",
        "deg": 2.8125,
        "lat_size": 64,
        "lon_size": 128,
        "has_poles": False,
        "recommended_patch_size": 4,
        "zarr_uri": (
            "gs://weatherbench2/datasets/era5/"
            "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
        ),
        "clim_uri": (
            "gs://weatherbench2/datasets/era5-hourly-climatology/"
            "1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr"
        ),
        "derived_from": "240x121",
        "note": "中解像度バランス型（240×121 キャッシュからローカル再格子化可能）",
    },
    "240x121": {
        "key": "240x121",
        "label": "240×121 (1.5°)",
        "short_label": "240×121",
        "deg": 1.5,
        "lat_size": 121,
        "lon_size": 240,
        "has_poles": True,
        "recommended_patch_size": 8,
        "zarr_uri": (
            "gs://weatherbench2/datasets/era5/"
            "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
        ),
        "clim_uri": (
            "gs://weatherbench2/datasets/era5-hourly-climatology/"
            "1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr"
        ),
        "derived_from": None,
        "note": "WB2 1.5° 公式準拠（GPU 推奨・ViT は patch_size=8 推奨）",
    },
}


def get_resolution_spec(resolution: str | None = None) -> dict[str, Any]:
    if not resolution:
        return RESOLUTION_SPECS["64x32"]
    norm = str(resolution).strip().lower().replace("×", "x").split(" ")[0]
    return RESOLUTION_SPECS.get(norm, RESOLUTION_SPECS["64x32"])


class NodeUI(BaseModel):
    x: float = 0.0
    y: float = 0.0


class NodeSpec(BaseModel):
    id: str
    op: str
    label: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    ui: NodeUI = Field(default_factory=NodeUI)


class EdgeSpec(BaseModel):
    id: str
    source: str
    source_handle: str = "out"
    target: str
    target_handle: str = "in"


class GraphSpec(BaseModel):
    domain: SpatialDomain | None = None
    nodes: list[NodeSpec] = Field(default_factory=list)
    edges: list[EdgeSpec] = Field(default_factory=list)


class ModelIR(BaseModel):
    schema_version: str = "0.1"
    name: str = "untitled-model"
    description: str = ""
    macro_graph: GraphSpec
    subgraphs: dict[str, GraphSpec] = Field(default_factory=dict)


STATIC_FEATURE_ORDER = ["orography", "land_sea_mask", "lat_sincos", "lon_sincos"]
STATIC_FEATURE_CHANNELS: dict[str, int] = {
    "orography": 1,
    "land_sea_mask": 1,
    "lat_sincos": 2,
    "lon_sincos": 2,
}
STATIC_FEATURE_SLICES: dict[str, list[int]] = {
    "orography": [0],
    "land_sea_mask": [1],
    "lat_sincos": [2, 3],
    "lon_sincos": [4, 5],
}

FORCING_FEATURE_ORDER = ["doy_sincos", "hour_sincos", "toa_solar"]
FORCING_FEATURE_CHANNELS: dict[str, int] = {
    "doy_sincos": 2,
    "hour_sincos": 2,
    "toa_solar": 1,
}


class DatasetConfig(BaseModel):
    variables: list[str] = Field(default_factory=lambda: ["Z500"])
    resolution: ResolutionKey = "64x32"
    start_year: int = 2010
    end_year: int = 2020
    step_hours: Literal[6, 12, 24] = 6
    history_steps: Literal[1, 2] = 2
    use_static: bool = True
    use_forcing: bool = True
    static_features: list[str] | None = None
    forcing_features: list[str] | None = None
    train_end_year: int = 2017
    val_year: int = 2018

    def grid_shape(self) -> tuple[int, int]:
        spec = get_resolution_spec(self.resolution)
        return int(spec["lat_size"]), int(spec["lon_size"])

    def resolved_static_features(self) -> list[str]:
        if self.static_features is not None:
            return [k for k in STATIC_FEATURE_ORDER if k in self.static_features]
        return list(STATIC_FEATURE_ORDER) if self.use_static else []

    def resolved_forcing_features(self) -> list[str]:
        if self.forcing_features is not None:
            return [k for k in FORCING_FEATURE_ORDER if k in self.forcing_features]
        # Default legacy use_forcing=True uses doy_sincos + hour_sincos (4ch) for checkpoint compatibility
        return ["doy_sincos", "hour_sincos"] if self.use_forcing else []

    def static_channel_count(self) -> int:
        return sum(STATIC_FEATURE_CHANNELS[k] for k in self.resolved_static_features())

    def forcing_channel_count(self) -> int:
        return sum(FORCING_FEATURE_CHANNELS[k] for k in self.resolved_forcing_features())


class TensorShapeInfo(BaseModel):
    domain: SpatialDomain
    dims: list[int]
    label: str


class DiagnosticHint(BaseModel):
    severity: DiagnosticSeverity
    code: str
    title: str
    message: str
    scope: str = "macro"
    node_id: str | None = None


class NodeDiagnostic(BaseModel):
    node_id: str
    scope: str
    op: str
    out_shape: TensorShapeInfo | None = None
    params: int = 0
    grad_norm: float = 1.0
    grad_health: GradHealth = "ok"
    note: str = ""


class ValidationResult(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[DiagnosticHint] = Field(default_factory=list)
    total_params: int = 0
    flops_per_sample: int = 0
    estimated_vram_gb: float = 0.0
    estimated_vram_batch_size: int = 32
    estimated_rollout_vram_gb: float = 0.0
    estimated_rollout_min_vram_gb: float = 0.0
    estimated_max_rollout_steps: int = 1
    vram_budget_gb: float = 15.0
    vram_budget_detected: bool = False
    estimated_t4_epoch_sec: float = 0.0
    ln_style: Literal["pre", "post", "mixed", "none"] = "none"
    head_mode: str = "residual_diff_norm"
    pad_modes: list[str] = Field(default_factory=list)
    has_global_skip: bool = False
    macro_node_shapes: dict[str, dict[str, TensorShapeInfo]] = Field(default_factory=dict)
    macro_edge_shapes: dict[str, TensorShapeInfo] = Field(default_factory=dict)
    subgraph_node_shapes: dict[str, dict[str, dict[str, TensorShapeInfo]]] = Field(
        default_factory=dict
    )
    subgraph_edge_shapes: dict[str, dict[str, TensorShapeInfo]] = Field(
        default_factory=dict
    )
    node_diagnostics: list[NodeDiagnostic] = Field(default_factory=list)
    subgraph_params: dict[str, int] = Field(default_factory=dict)


def _ico_nodes(level: int) -> int:
    lvl = max(1, min(3, int(level)))
    return 10 * (4**lvl) + 2


def _ico_edges(level: int, multimesh: bool = True) -> int:
    lvl = max(1, min(3, int(level)))
    return 20 * (4 ** (lvl + 1) - 1) if multimesh else 60 * (4**lvl)


def _infer_ico_level(num_nodes: int) -> int | None:
    for lvl in (1, 2, 3):
        if _ico_nodes(lvl) == num_nodes:
            return lvl
    return None


def _format_shape(domain: SpatialDomain, dims: list[int]) -> TensorShapeInfo:
    if domain == "Grid":
        # [B, H, W, D]
        label = f"[B, {dims[1]}, {dims[2]}, {dims[3]}]"
    elif domain in ("Tokens", "Mesh"):
        # [B, N, D] or [B, V, D]
        label = f"[B, {dims[1]}, {dims[2]}]"
    else:
        # Spectral [B, K_lat, K_lon, D]
        label = f"[B, {dims[1]}, {dims[2]}, {dims[3]}]"
    return TensorShapeInfo(domain=domain, dims=dims, label=label)


def _channel_dim(info: TensorShapeInfo) -> int:
    return info.dims[-1]


def _spatial_size(info: TensorShapeInfo) -> int:
    if info.domain in ("Tokens", "Mesh"):
        return info.dims[1]
    return info.dims[1] * info.dims[2]


def _input_channels(dataset: DatasetConfig) -> tuple[int, int]:
    c_prog = max(1, len(dataset.variables))
    c_static = dataset.static_channel_count()
    c_forcing = dataset.forcing_channel_count()
    total = c_prog * dataset.history_steps + c_static + c_forcing
    return total, c_prog


def _topo_sort(graph: GraphSpec, scope_name: str) -> tuple[list[NodeSpec], list[str]]:
    node_map = {n.id: n for n in graph.nodes}
    indeg: dict[str, int] = {n.id: 0 for n in graph.nodes}
    adj: dict[str, list[str]] = defaultdict(list)
    errors: list[str] = []

    if len(node_map) != len(graph.nodes):
        errors.append(f"[{scope_name}] 重複したノードIDが存在します。")

    for e in graph.edges:
        if e.source not in node_map or e.target not in node_map:
            errors.append(
                f"[{scope_name}] エッジ '{e.id}' が存在しないノードを参照しています ({e.source} -> {e.target})。"
            )
            continue
        adj[e.source].append(e.target)
        indeg[e.target] += 1

    queue = deque([nid for nid, d in indeg.items() if d == 0])
    order: list[NodeSpec] = []
    while queue:
        nid = queue.popleft()
        order.append(node_map[nid])
        for nxt in adj[nid]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(graph.nodes):
        errors.append(f"[{scope_name}] グラフ内に循環（サイクル）が検出されました。")
    return order, errors


def _detect_ln_style_in_subgraph(graph: GraphSpec) -> Literal["pre", "post", "mixed", "none"]:
    node_map = {n.id: n for n in graph.nodes}
    incoming: dict[str, list[str]] = defaultdict(list)
    outgoing: dict[str, list[str]] = defaultdict(list)
    for e in graph.edges:
        incoming[e.target].append(e.source)
        outgoing[e.source].append(e.target)

    norm_ops = {"LayerNorm", "RMSNorm", "GroupNorm"}
    mixer_ops = {"MultiHeadSelfAttention", "CircularConv2d", "SpectralConv2d", "MeshGraphConv", "MLP"}
    add_ops = {"Add", "LayerScaleAdd"}

    pre_hits = 0
    post_hits = 0

    for n in graph.nodes:
        if n.op not in norm_ops:
            continue
        preds = [node_map[p].op for p in incoming.get(n.id, []) if p in node_map]
        succs = [node_map[s].op for s in outgoing.get(n.id, []) if s in node_map]
        # In Post-LN, LayerNorm sits on the residual stream immediately after Add
        # (its output goes to Output, or to BOTH the next mixer and the next Add skip).
        is_post = any(op in add_ops for op in preds) and (
            "Output" in succs
            or any(op in add_ops for op in succs)
            or not any(op in mixer_ops for op in succs)
        )
        if is_post:
            post_hits += 1
        elif any(op in mixer_ops for op in succs):
            pre_hits += 1

    if post_hits > 0 and pre_hits == 0:
        return "post"
    if pre_hits > 0 and post_hits == 0:
        return "pre"
    if post_hits > 0 and pre_hits > 0:
        return "mixed"
    return "none"


def _infer_single_op(
    node: NodeSpec,
    inputs: dict[str, TensorShapeInfo],
    dataset: DatasetConfig,
    scope: str,
) -> tuple[dict[str, TensorShapeInfo], int, int, list[str]]:
    """Return (outputs_by_handle, params, flops_per_sample, errors)."""
    op = node.op
    p = node.params
    errs: list[str] = []
    c_total, c_prog = _input_channels(dataset)
    lat_size, lon_size = dataset.grid_shape()

    if op == "WeatherInput":
        x_shape = _format_shape("Grid", [1, lat_size, lon_size, c_total])
        base_shape = _format_shape("Grid", [1, lat_size, lon_size, c_prog])
        return {"x": x_shape, "out": x_shape, "prog_last": base_shape}, 0, 0, errs

    if op == "Input":
        inp = inputs.get("in") or inputs.get("__external__")
        if inp is None:
            errs.append(f"[{scope}:{node.id}] Input ノードへの入力形状が不明です。")
            return {}, 0, 0, errs
        return {"out": inp}, 0, 0, errs

    if op == "Output":
        inp = inputs.get("in")
        if inp is None:
            errs.append(f"[{scope}:{node.id}] Output ノードが未接続です。")
            return {}, 0, 0, errs
        return {"out": inp}, 0, 0, errs

    if op == "ForecastHead":
        delta = inputs.get("delta") or inputs.get("in")
        if delta is None:
            errs.append(f"[{scope}:{node.id}] ForecastHead の delta 入力が未接続です。")
            return {}, 0, 0, errs
        if delta.domain != "Grid":
            bridge = "Mesh→Grid (MeshToGrid)" if delta.domain == "Mesh" else "Unpatchify または Tokens→Grid"
            errs.append(
                f"[{scope}:{node.id}] ForecastHead は Grid 入力が必要です（現在: {delta.domain}）。手前に {bridge} を挟んでください。"
            )
            return {}, 0, 0, errs
        mode = str(p.get("mode", "residual_diff_norm"))
        base = inputs.get("base")
        if mode != "direct" and base is None:
            errs.append(
                f"[{scope}:{node.id}] 残差モード ({mode}) では base 入力（in.prog_last）を接続してください。"
            )
        out_h, out_w = delta.dims[1], delta.dims[2]
        if (
            base is not None
            and base.domain == "Grid"
            and abs(delta.dims[1] - base.dims[1]) <= 3
            and abs(delta.dims[2] - base.dims[2]) <= 3
        ):
            out_h, out_w = base.dims[1], base.dims[2]
        d_in = _channel_dim(delta)
        params = d_in * c_prog + c_prog
        flops = 2 * out_h * out_w * d_in * c_prog
        out = _format_shape("Grid", [1, out_h, out_w, c_prog])
        return {"out": out}, params, flops, errs

    # Gather primary input
    inp = inputs.get("in")
    if op in ("Add", "LayerScaleAdd", "Concat"):
        a = inputs.get("a")
        b = inputs.get("b")
        if a is None or b is None:
            # Allow fallback if a single handle isn't connected yet
            errs.append(f"[{scope}:{node.id}] {op} には a と b の両方の入力が必要です。")
            avail = a or b
            if avail is None:
                return {}, 0, 0, errs
            return {"out": avail}, 0, 0, errs
        if a.domain != b.domain:
            errs.append(
                f"[{scope}:{node.id}] {op} の入力ドメインが不一致です ({a.domain} vs {b.domain})。空間変換ノード（PatchEmbed / Grid→Tokens / Grid→Mesh 等）で型を揃えてください。"
            )
            return {}, 0, 0, errs
        aligned_spatial = a.dims[:-1]
        if a.dims[:-1] != b.dims[:-1]:
            if (
                a.domain == "Grid"
                and abs(a.dims[1] - b.dims[1]) <= 3
                and abs(a.dims[2] - b.dims[2]) <= 3
            ):
                aligned_spatial = [a.dims[0], min(a.dims[1], b.dims[1]), min(a.dims[2], b.dims[2])]
            else:
                errs.append(
                    f"[{scope}:{node.id}] {op} の空間サイズが不一致です ({a.label} vs {b.label})。"
                )
                return {}, 0, 0, errs
        if op == "Concat":
            out_dims = [*aligned_spatial, a.dims[-1] + b.dims[-1]]
            return {"out": _format_shape(a.domain, out_dims)}, 0, 0, errs
        if a.dims[-1] != b.dims[-1]:
            errs.append(
                f"[{scope}:{node.id}] {op} のチャネル数が不一致です ({a.dims[-1]} vs {b.dims[-1]})。"
            )
            return {}, 0, 0, errs
        out_shape = _format_shape(a.domain, [*aligned_spatial, a.dims[-1]])
        if op == "LayerScaleAdd":
            return {"out": out_shape}, a.dims[-1], _spatial_size(out_shape) * a.dims[-1], errs
        return {"out": out_shape}, 0, _spatial_size(out_shape) * a.dims[-1], errs

    if inp is None:
        errs.append(f"[{scope}:{node.id}] {op} の入力が未接続です。")
        return {}, 0, 0, errs

    d_in = _channel_dim(inp)

    if op == "PatchEmbed":
        if inp.domain != "Grid":
            errs.append(f"[{scope}:{node.id}] PatchEmbed は Grid 入力が必要です（現在: {inp.domain}）。")
            return {}, 0, 0, errs
        ps = max(1, int(p.get("patch_size", 2)))
        embed_dim = int(p.get("embed_dim", 128))
        h, w = inp.dims[1], inp.dims[2]
        if ps > max(h, w):
            errs.append(
                f"[{scope}:{node.id}] patch_size={ps} が格子サイズ ({h}×{w}) を超えています。"
            )
            return {}, 0, 0, errs
        grid_h = math.ceil(h / ps)
        grid_w = math.ceil(w / ps)
        n_tok = grid_h * grid_w
        params = ps * ps * d_in * embed_dim + embed_dim
        if str(p.get("pos_embed", "sin2d")) == "learned":
            params += n_tok * embed_dim
        flops = 2 * n_tok * (ps * ps * d_in) * embed_dim
        return {"out": _format_shape("Tokens", [1, n_tok, embed_dim])}, params, flops, errs

    if op == "Unpatchify":
        if inp.domain != "Tokens":
            errs.append(f"[{scope}:{node.id}] Unpatchify は Tokens 入力が必要です（現在: {inp.domain}）。")
            return {}, 0, 0, errs
        ps = max(1, int(p.get("patch_size", 2)))
        out_dim = int(p.get("out_dim", d_in // 2 if d_in >= 64 else d_in))
        n_tok = inp.dims[1]
        expected_n = math.ceil(lat_size / ps) * math.ceil(lon_size / ps)
        if n_tok != expected_n:
            errs.append(
                f"[{scope}:{node.id}] トークン数 {n_tok} は patch_size={ps} の期待値 {expected_n} と不一致です。"
            )
            return {}, 0, 0, errs
        params = d_in * (ps * ps * out_dim) + (ps * ps * out_dim)
        flops = 2 * n_tok * d_in * (ps * ps * out_dim)
        return {"out": _format_shape("Grid", [1, lat_size, lon_size, out_dim])}, params, flops, errs

    if op == "GridToTokens":
        if inp.domain != "Grid":
            errs.append(f"[{scope}:{node.id}] GridToTokens は Grid 入力が必要です（現在: {inp.domain}）。")
            return {}, 0, 0, errs
        h, w = inp.dims[1], inp.dims[2]
        n_tok = h * w
        pe = str(p.get("pos_embed", "sin2d"))
        params = n_tok * d_in if pe == "learned" else 0
        flops = n_tok * d_in if pe != "none" else 0
        return {"out": _format_shape("Tokens", [1, n_tok, d_in])}, params, flops, errs

    if op == "TokensToGrid":
        if inp.domain != "Tokens":
            errs.append(f"[{scope}:{node.id}] TokensToGrid は Tokens 入力が必要です（現在: {inp.domain}）。")
            return {}, 0, 0, errs
        n_tok = inp.dims[1]
        raw_div = p.get("scale_div", "auto")
        target_hw: tuple[int, int] | None = None
        if str(raw_div) == "auto":
            for s in (1, 2, 4, 8, 16):
                th = math.ceil(lat_size / s)
                tw = math.ceil(lon_size / s)
                if th * tw == n_tok:
                    target_hw = (th, tw)
                    break
        else:
            s = max(1, int(raw_div))
            th = math.ceil(lat_size / s)
            tw = math.ceil(lon_size / s)
            if th * tw == n_tok:
                target_hw = (th, tw)
            else:
                errs.append(
                    f"[{scope}:{node.id}] トークン数 {n_tok} は scale_div={s} の格子 {th}×{tw} ({th * tw}) と不一致です。"
                )
                return {}, 0, 0, errs
        if target_hw is None:
            valid_counts = [f"÷{s}={math.ceil(lat_size / s) * math.ceil(lon_size / s)}" for s in (1, 2, 4, 8)]
            errs.append(
                f"[{scope}:{node.id}] トークン数 {n_tok} に対応する格子サイズを自動特定できません（候補: {', '.join(valid_counts)}）。"
            )
            return {}, 0, 0, errs
        return {"out": _format_shape("Grid", [1, target_hw[0], target_hw[1], d_in])}, 0, 0, errs

    if op == "GridDownsample":
        if inp.domain != "Grid":
            bridge = "Mesh→Grid (MeshToGrid)" if inp.domain == "Mesh" else "Unpatchify または Tokens→Grid"
            errs.append(
                f"[{scope}:{node.id}] GridDownsample は Grid 入力が必要です（現在: {inp.domain}）。手前に {bridge} を挟んでください。"
            )
            return {}, 0, 0, errs
        scale = max(2, int(p.get("scale", 2)))
        out_dim = int(p.get("out_dim", d_in))
        h, w = math.ceil(inp.dims[1] / scale), math.ceil(inp.dims[2] / scale)
        if h < 1 or w < 1:
            errs.append(f"[{scope}:{node.id}] ダウンサンプリング後のサイズが小さすぎます ({h}×{w})。")
            return {}, 0, 0, errs
        params = scale * scale * d_in * out_dim + out_dim
        flops = 2 * h * w * scale * scale * d_in * out_dim
        return {"out": _format_shape("Grid", [1, h, w, out_dim])}, params, flops, errs

    if op == "GridUpsample":
        if inp.domain != "Grid":
            bridge = "Mesh→Grid (MeshToGrid)" if inp.domain == "Mesh" else "Unpatchify または Tokens→Grid"
            errs.append(
                f"[{scope}:{node.id}] GridUpsample は Grid 入力が必要です（現在: {inp.domain}）。手前に {bridge} を挟んでください。"
            )
            return {}, 0, 0, errs
        scale = max(2, int(p.get("scale", 2)))
        out_dim = int(p.get("out_dim", d_in))
        h = min(inp.dims[1] * scale, lat_size)
        w = min(inp.dims[2] * scale, lon_size)
        params = d_in * out_dim + out_dim
        flops = 2 * h * w * d_in * out_dim
        return {"out": _format_shape("Grid", [1, h, w, out_dim])}, params, flops, errs

    if op in ("LayerNorm", "RMSNorm", "GroupNorm"):
        if op == "LayerNorm":
            params = 2 * d_in
        elif op == "RMSNorm":
            params = d_in
        else:
            groups = max(1, int(p.get("groups", 8)))
            if d_in % groups != 0:
                errs.append(
                    f"[{scope}:{node.id}] GroupNorm の groups={groups} がチャネル数 {d_in} を割り切れません。"
                )
            params = 2 * d_in
        flops = 4 * _spatial_size(inp) * d_in
        return {"out": inp}, params, flops, errs

    if op == "Activation":
        flops = _spatial_size(inp) * d_in
        return {"out": inp}, 0, flops, errs

    if op == "Dropout":
        return {"out": inp}, 0, 0, errs

    if op == "MultiHeadSelfAttention":
        if inp.domain not in ("Tokens", "Mesh"):
            errs.append(
                f"[{scope}:{node.id}] MultiHeadSelfAttention は Tokens または Mesh 入力が必要です（現在: {inp.domain}）。手前に PatchEmbed / Grid→Tokens または Grid→Mesh を挟んでください。"
            )
            return {}, 0, 0, errs
        heads = max(1, int(p.get("heads", 4)))
        if d_in % heads != 0:
            errs.append(
                f"[{scope}:{node.id}] heads={heads} が埋め込み次元 {d_in} を割り切れません。"
            )
        n_tok = inp.dims[1]
        # qkv + proj
        params = 4 * d_in * d_in + 4 * d_in
        flops = 2 * n_tok * (4 * d_in * d_in) + 4 * n_tok * n_tok * d_in
        return {"out": inp}, params, flops, errs

    if op == "CircularConv2d":
        if inp.domain != "Grid":
            bridge = "Mesh→Grid (MeshToGrid)" if inp.domain == "Mesh" else "Unpatchify または Tokens→Grid"
            errs.append(
                f"[{scope}:{node.id}] CircularConv2d は Grid 入力が必要です（現在: {inp.domain}）。手前に {bridge} を挟んでください。"
            )
            return {}, 0, 0, errs
        k = max(1, int(p.get("kernel_size", 3)))
        depthwise = bool(p.get("depthwise", False))
        out_dim = d_in if depthwise else int(p.get("out_dim", d_in))
        h, w = inp.dims[1], inp.dims[2]
        if depthwise:
            params = k * k * d_in + d_in
            flops = 2 * h * w * k * k * d_in
        else:
            params = k * k * d_in * out_dim + out_dim
            flops = 2 * h * w * k * k * d_in * out_dim
        return {"out": _format_shape("Grid", [1, h, w, out_dim])}, params, flops, errs

    if op == "SpectralConv2d":
        if inp.domain not in ("Grid", "Spectral"):
            bridge = "Mesh→Grid (MeshToGrid)" if inp.domain == "Mesh" else "Unpatchify または Tokens→Grid"
            errs.append(
                f"[{scope}:{node.id}] SpectralConv2d は Grid 入力が必要です（現在: {inp.domain}）。手前に {bridge} を挟んでください。"
            )
            return {}, 0, 0, errs
        h, w = inp.dims[1], inp.dims[2]
        m_lat = max(1, min(h, int(p.get("modes_lat", 12))))
        m_lon = max(1, min(w // 2 + 1, int(p.get("modes_lon", 20))))
        hidden = max(16, int(p.get("hidden_dim", d_in)))
        # Block-diagonal / low-rank complex spectral mixing (AFNO-style)
        params = 2 * (m_lat * m_lon * d_in // max(1, d_in // 16)) * 2 + 2 * d_in * hidden
        params = max(params, 2 * d_in * d_in)
        flops = 4 * h * w * d_in * d_in // 2 + int(5 * h * w * d_in * 6)
        return {"out": _format_shape(inp.domain, [1, h, w, d_in])}, params, flops, errs

    if op == "MLP":
        ratio = float(p.get("ratio", 4))
        act = str(p.get("act", "gelu"))
        hidden = max(4, int(round(d_in * ratio)))
        out_dim = int(p.get("out_dim", d_in))
        if act == "swiglu":
            params = d_in * (2 * hidden) + 2 * hidden + hidden * out_dim + out_dim
            flops = 2 * _spatial_size(inp) * (d_in * 2 * hidden + hidden * out_dim)
        else:
            params = d_in * hidden + hidden + hidden * out_dim + out_dim
            flops = 2 * _spatial_size(inp) * (d_in * hidden + hidden * out_dim)
        out_dims = [*inp.dims[:-1], out_dim]
        return {"out": _format_shape(inp.domain, out_dims)}, params, flops, errs

    if op == "GridToMesh":
        if inp.domain != "Grid":
            errs.append(f"[{scope}:{node.id}] GridToMesh は Grid 入力が必要です（現在: {inp.domain}）。")
            return {}, 0, 0, errs
        lvl = max(1, min(3, int(p.get("mesh_level", 2))))
        embed_dim = int(p.get("embed_dim", 128))
        k = max(1, min(6, int(p.get("k_neighbors", 3))))
        h, w = inp.dims[1], inp.dims[2]
        v = _ico_nodes(lvl)
        e_g2m = h * w * min(k, v)
        params = d_in * embed_dim + 2 * embed_dim * embed_dim + 12 * embed_dim
        flops = 2 * (h * w * d_in * embed_dim + e_g2m * embed_dim * embed_dim + v * embed_dim * embed_dim)
        return {"out": _format_shape("Mesh", [1, v, embed_dim])}, params, flops, errs

    if op == "MeshGraphConv":
        if inp.domain != "Mesh":
            errs.append(
                f"[{scope}:{node.id}] MeshGraphConv は Mesh 入力が必要です（現在: {inp.domain}）。手前に Grid→Mesh (GridToMesh) を挟んでください。"
            )
            return {}, 0, 0, errs
        v = inp.dims[1]
        lvl = _infer_ico_level(v)
        if lvl is None:
            errs.append(
                f"[{scope}:{node.id}] Mesh 頂点数 {v} が正二十面体メッシュ（42 / 162 / 642）と一致しません。"
            )
            return {}, 0, 0, errs
        multimesh = bool(p.get("multimesh", True))
        e = _ico_edges(lvl, multimesh)
        params = 6 * d_in * d_in + 9 * d_in
        flops = 2 * (2 * v * d_in * d_in + e * d_in * d_in + 3 * v * d_in * d_in)
        return {"out": inp}, params, flops, errs

    if op == "MeshToGrid":
        if inp.domain != "Mesh":
            errs.append(f"[{scope}:{node.id}] MeshToGrid は Mesh 入力が必要です（現在: {inp.domain}）。")
            return {}, 0, 0, errs
        v = inp.dims[1]
        lvl = _infer_ico_level(v)
        if lvl is None:
            errs.append(
                f"[{scope}:{node.id}] Mesh 頂点数 {v} が正二十面体メッシュ（42 / 162 / 642）と一致しません。"
            )
            return {}, 0, 0, errs
        out_dim = int(p.get("out_dim", d_in // 2 if d_in >= 64 else d_in))
        k = max(1, min(6, int(p.get("k_neighbors", 3))))
        g = lat_size * lon_size
        params = d_in * out_dim + out_dim * out_dim + 7 * out_dim
        flops = 2 * (v * d_in * out_dim + g * out_dim * out_dim + g * min(k, v) * out_dim)
        return {"out": _format_shape("Grid", [1, lat_size, lon_size, out_dim])}, params, flops, errs

    if op == "Linear":
        out_dim = int(p.get("out_dim", d_in))
        params = d_in * out_dim + out_dim
        flops = 2 * _spatial_size(inp) * d_in * out_dim
        out_dims = [*inp.dims[:-1], out_dim]
        return {"out": _format_shape(inp.domain, out_dims)}, params, flops, errs

    errs.append(f"[{scope}:{node.id}] 未知のオペレーター '{op}' です。")
    return {}, 0, 0, errs


def _estimate_op_act_bytes(
    node: NodeSpec,
    inputs: dict[str, TensorShapeInfo],
    outs: dict[str, TensorShapeInfo],
) -> int:
    """Estimate saved activation bytes per single sample (AMP fp16/bf16 training)."""
    op = node.op
    if op in ("Input", "Output", "Subgraph", "RepeatBlock"):
        return 0
    inp = inputs.get("in") or inputs.get("a")
    out = outs.get("out")
    in_elems = (_spatial_size(inp) * inp.dims[-1]) if (inp is not None and inp.dims) else 0
    out_elems = (_spatial_size(out) * out.dims[-1]) if (out is not None and out.dims) else 0
    p = node.params

    if op == "MultiHeadSelfAttention" and inp is not None and inp.domain in ("Tokens", "Mesh"):
        n_tok = inp.dims[1]
        d = inp.dims[-1]
        heads = max(1, int(p.get("heads", 4)))
        # QKV + proj saved tensors (fp16) + [heads, N, N] attention scores/softmax/backward buffers
        # (especially on Turing/T4 where FlashAttention-2 is unavailable and math SDPA materializes N×N).
        return 12 * n_tok * d + 6 * heads * n_tok * n_tok

    if op == "GridToMesh" and inp is not None and out is not None:
        h, w = inp.dims[1], inp.dims[2]
        d = out.dims[-1]
        k = max(1, min(6, int(p.get("k_neighbors", 3))))
        e_g2m = h * w * k
        return 2 * (in_elems + out_elems + 2 * e_g2m * d)

    if op == "MeshGraphConv" and inp is not None and inp.domain == "Mesh":
        v = inp.dims[1]
        d = inp.dims[-1]
        lvl = _infer_ico_level(v) or 2
        multimesh = bool(p.get("multimesh", True))
        e = _ico_edges(lvl, multimesh)
        # u, w, edge messages (pre/post SiLU), agg, node MLP hidden
        return 2 * (5 * v * d + 2 * e * d)

    if op == "MeshToGrid" and inp is not None and out is not None:
        g = out.dims[1] * out.dims[2]
        d = out.dims[-1]
        k = max(1, min(6, int(p.get("k_neighbors", 3))))
        return 2 * (in_elems + out_elems + g * k * d)

    if op == "MLP" and inp is not None:
        d = inp.dims[-1]
        ratio = float(p.get("ratio", 4))
        act = str(p.get("act", "gelu"))
        hidden = max(4, int(round(d * ratio)))
        spat = _spatial_size(inp)
        hidden_mult = 3 if act == "swiglu" else 2
        return (in_elems + out_elems + spat * hidden * hidden_mult) * 2

    if op in ("LayerNorm", "RMSNorm", "GroupNorm"):
        return 4 * out_elems

    if op == "SpectralConv2d":
        return 12 * out_elems

    if op == "CircularConv2d":
        return 2 * in_elems + 4 * out_elems

    if op in ("PatchEmbed", "Unpatchify", "GridDownsample", "GridUpsample", "Linear", "ForecastHead"):
        return 2 * (in_elems + out_elems)

    return 2 * out_elems


def _validate_subgraph(
    ref: str,
    graph: GraphSpec,
    external_inputs: dict[str, TensorShapeInfo],
    dataset: DatasetConfig,
    depth: int = 0,
) -> tuple[
    dict[str, TensorShapeInfo],
    dict[str, dict[str, TensorShapeInfo]],
    dict[str, TensorShapeInfo],
    int,
    int,
    int,
    list[NodeDiagnostic],
    list[str],
    list[str],
]:
    """Validate a subgraph DAG and return outputs, shapes, params, flops, act_bytes, diags, errors, pad_modes."""
    errs: list[str] = []
    if depth > 4:
        return {}, {}, {}, 0, 0, 0, [], [f"[{ref}] サブグラフのネストが深すぎます。"], []

    order, sort_errs = _topo_sort(graph, ref)
    errs.extend(sort_errs)
    if sort_errs:
        return {}, {}, {}, 0, 0, 0, [], errs, []

    node_outputs: dict[str, dict[str, TensorShapeInfo]] = {}
    edge_shapes: dict[str, TensorShapeInfo] = {}
    diags: list[NodeDiagnostic] = []
    pad_modes: list[str] = []
    total_params = 0
    total_flops = 0
    total_act_bytes = 0
    subgraph_out: dict[str, TensorShapeInfo] = {}

    incoming_edges: dict[str, list[EdgeSpec]] = defaultdict(list)
    for e in graph.edges:
        incoming_edges[e.target].append(e)

    for node in order:
        inp_map: dict[str, TensorShapeInfo] = {}
        for e in incoming_edges.get(node.id, []):
            src_outs = node_outputs.get(e.source, {})
            sh = src_outs.get(e.source_handle) or src_outs.get("out")
            if sh is not None:
                inp_map[e.target_handle] = sh
                edge_shapes[e.id] = sh

        if node.op == "Input":
            handle_key = str(node.params.get("port", "in"))
            ext = external_inputs.get(handle_key) or external_inputs.get("in")
            if ext is not None:
                inp_map["__external__"] = ext

        if node.op == "CircularConv2d":
            pad_modes.append(str(node.params.get("pad_mode", "spherical")))

        outs, n_params, n_flops, n_errs = _infer_single_op(node, inp_map, dataset, ref)
        errs.extend(n_errs)
        node_outputs[node.id] = outs
        total_params += n_params
        total_flops += n_flops
        total_act_bytes += _estimate_op_act_bytes(node, inp_map, outs)

        if node.op == "Output" and "out" in outs:
            out_port = str(node.params.get("port", "out"))
            subgraph_out[out_port] = outs["out"]

        primary_out = outs.get("out") or (next(iter(outs.values())) if outs else None)
        diags.append(
            NodeDiagnostic(
                node_id=node.id,
                scope=ref,
                op=node.op,
                out_shape=primary_out,
                params=n_params,
                grad_norm=1.0,
                grad_health="error" if n_errs else "ok",
                note="; ".join(n_errs) if n_errs else "",
            )
        )

    if not subgraph_out and order:
        last_outs = node_outputs.get(order[-1].id, {})
        if "out" in last_outs:
            subgraph_out["out"] = last_outs["out"]

    return (
        subgraph_out,
        node_outputs,
        edge_shapes,
        total_params,
        total_flops,
        total_act_bytes,
        diags,
        errs,
        pad_modes,
    )


def validate_and_infer(
    ir: ModelIR,
    dataset: DatasetConfig,
    *,
    batch_size: int = 32,
    max_rollout_steps: int = 1,
    vram_budget_gb: float | None = None,
) -> ValidationResult:
    """Validate macro & subgraph DAGs, infer shapes, compute cost, and emit educational hints."""
    errors: list[str] = []
    warnings: list[DiagnosticHint] = []
    pad_modes: list[str] = []
    node_diags: list[NodeDiagnostic] = []

    macro_order, sort_errs = _topo_sort(ir.macro_graph, "macro")
    errors.extend(sort_errs)

    macro_node_shapes: dict[str, dict[str, TensorShapeInfo]] = {}
    macro_edge_shapes: dict[str, TensorShapeInfo] = {}
    sg_node_shapes: dict[str, dict[str, dict[str, TensorShapeInfo]]] = {}
    sg_edge_shapes: dict[str, dict[str, TensorShapeInfo]] = {}
    sg_params: dict[str, int] = {}
    sg_input_shapes: dict[str, TensorShapeInfo] = {}
    referenced_refs: set[str] = set()

    total_params = 0
    total_flops = 0
    total_act_bytes = 0
    head_mode = "residual_diff_norm"
    has_global_skip = False
    ln_styles: list[str] = []

    incoming: dict[str, list[EdgeSpec]] = defaultdict(list)
    for e in ir.macro_graph.edges:
        incoming[e.target].append(e)

    if not sort_errs:
        for node in macro_order:
            inp_map: dict[str, TensorShapeInfo] = {}
            for e in incoming.get(node.id, []):
                src_outs = macro_node_shapes.get(e.source, {})
                sh = src_outs.get(e.source_handle) or src_outs.get("out")
                if sh is not None:
                    inp_map[e.target_handle] = sh
                    macro_edge_shapes[e.id] = sh
                if e.source_handle == "prog_last" and node.op == "ForecastHead":
                    has_global_skip = True

            if node.op in ("Subgraph", "RepeatBlock"):
                ref = str(node.params.get("ref", ""))
                referenced_refs.add(ref)
                sg = ir.subgraphs.get(ref)
                if sg is None:
                    errors.append(
                        f"[macro:{node.id}] 参照先のサブグラフ '{ref}' が見つかりません。"
                    )
                    macro_node_shapes[node.id] = {}
                    continue

                cur_in_sh = inp_map.get("in")
                if cur_in_sh is not None:
                    prev_in_sh = sg_input_shapes.get(ref)
                    if prev_in_sh is not None and (
                        prev_in_sh.domain != cur_in_sh.domain or prev_in_sh.dims != cur_in_sh.dims
                    ):
                        errors.append(
                            f"[macro:{node.id}] サブグラフ '{ref}' が異なる入力形状 ({prev_in_sh.label} vs {cur_in_sh.label}) で複数回参照されています。別ブランチにする場合は新規サブグラフを作成してください。"
                        )
                    else:
                        sg_input_shapes[ref] = cur_in_sh

                repeat = max(1, int(node.params.get("repeat", 1))) if node.op == "RepeatBlock" else 1
                share_weights = bool(node.params.get("share_weights", False))

                sg_out, s_n_sh, s_e_sh, s_p, s_f, s_act, s_d, s_errs, s_pads = _validate_subgraph(
                    ref, sg, inp_map, dataset, depth=1
                )
                errors.extend(s_errs)
                if node.op == "RepeatBlock" and repeat >= 2:
                    sg_in_sh = inp_map.get("in")
                    sg_out_sh = sg_out.get("out")
                    if sg_in_sh is not None and sg_out_sh is not None and (
                        sg_in_sh.domain != sg_out_sh.domain or sg_in_sh.dims != sg_out_sh.dims
                    ):
                        errors.append(
                            f"[macro:{node.id}] RepeatBlock (repeat={repeat}) の内部サブグラフ '{ref}' は入力形状 {sg_in_sh.label} ({sg_in_sh.domain}) と出力形状 {sg_out_sh.label} ({sg_out_sh.domain}) が一致している必要があります（2周目以降で次元不一致になるため）。"
                        )
                pad_modes.extend(s_pads)
                sg_node_shapes[ref] = s_n_sh
                sg_edge_shapes[ref] = s_e_sh
                sg_params[ref] = s_p

                eff_params = s_p if (node.op == "RepeatBlock" and share_weights) else s_p * repeat
                eff_flops = s_f * repeat
                total_params += eff_params
                total_flops += eff_flops
                total_act_bytes += s_act * repeat
                macro_node_shapes[node.id] = sg_out

                # Detect Pre-LN vs Post-LN in RepeatBlock / processor-like subgraphs
                st = _detect_ln_style_in_subgraph(sg)
                if st != "none":
                    ln_styles.append(st)

                # Attach simulated gradient health to subgraph diagnostics
                if st == "post" and repeat >= 3:
                    for d in s_d:
                        if d.op in ("LayerNorm", "RMSNorm"):
                            d.grad_norm = round(1.85 + 0.35 * repeat, 2)
                            d.grad_health = "warn"
                            d.note = "Post-LN では深層化時に初期勾配が不安定になりやすい傾向があります。"
                        elif d.op in ("MultiHeadSelfAttention", "CircularConv2d", "MeshGraphConv"):
                            d.grad_norm = round(2.4 + 0.25 * repeat, 2)
                            d.grad_health = "warn"
                        else:
                            d.grad_norm = round(1.3 + 0.1 * repeat, 2)
                else:
                    for idx, d in enumerate(s_d):
                        d.grad_norm = round(0.85 + 0.08 * ((idx % 4)), 2)

                node_diags.extend(s_d)
                primary_out = sg_out.get("out") or (next(iter(sg_out.values())) if sg_out else None)
                node_diags.append(
                    NodeDiagnostic(
                        node_id=node.id,
                        scope="macro",
                        op=node.op,
                        out_shape=primary_out,
                        params=eff_params,
                        grad_norm=2.6 if (st == "post" and repeat >= 3) else 0.96,
                        grad_health="error"
                        if s_errs
                        else ("warn" if (st == "post" and repeat >= 3) else "ok"),
                        note=f"ref={ref}" + (f" ×{repeat}" if repeat > 1 else ""),
                    )
                )
            else:
                if node.op == "ForecastHead":
                    head_mode = str(node.params.get("mode", "residual_diff_norm"))
                    if "base" in inp_map:
                        has_global_skip = True
                if node.op == "CircularConv2d":
                    pad_modes.append(str(node.params.get("pad_mode", "spherical")))

                outs, n_params, n_flops, n_errs = _infer_single_op(
                    node, inp_map, dataset, "macro"
                )
                errors.extend(n_errs)
                macro_node_shapes[node.id] = outs
                total_params += n_params
                total_flops += n_flops
                total_act_bytes += _estimate_op_act_bytes(node, inp_map, outs)
                primary_out = outs.get("out") or (next(iter(outs.values())) if outs else None)
                node_diags.append(
                    NodeDiagnostic(
                        node_id=node.id,
                        scope="macro",
                        op=node.op,
                        out_shape=primary_out,
                        params=n_params,
                        grad_norm=1.0,
                        grad_health="error" if n_errs else "ok",
                        note="; ".join(n_errs) if n_errs else "",
                    )
                )

    # Determine overall LN style
    if not ln_styles:
        overall_ln: Literal["pre", "post", "mixed", "none"] = "none"
    elif all(s == "pre" for s in ln_styles):
        overall_ln = "pre"
    elif all(s == "post" for s in ln_styles):
        overall_ln = "post"
    else:
        overall_ln = "mixed"

    # Educational diagnostic hints
    if overall_ln == "post":
        warnings.append(
            DiagnosticHint(
                severity="warn",
                code="POST_LN_STABILITY",
                title="Post-LN 構成を検出",
                message=(
                    "LayerNorm が残差 Add の後に配置されています。初期学習が不安定になりやすく、"
                    "Warmup を長めに取るか Pre-LN（Attention/Conv の前）へ移すと収束が安定します。"
                ),
                scope="subgraph",
            )
        )
    elif overall_ln == "pre":
        warnings.append(
            DiagnosticHint(
                severity="ok",
                code="PRE_LN_OK",
                title="Pre-LN（安定構成）",
                message="正規化が各サブレイヤーの直前にあるため、残差経路の勾配がスムーズに伝わります。",
                scope="subgraph",
            )
        )

    if head_mode == "direct" or not has_global_skip:
        warnings.append(
            DiagnosticHint(
                severity="warn",
                code="DIRECT_HEAD",
                title="大域残差スキップなし（直接予測）",
                message=(
                    "6時間後の場 x_{t+1} を直接予測すると、初期状態から気候場全体を再構成する必要があります。"
                    "in.prog_last -> head.base を繋ぎ residual_diff_norm にすると収束・精度が大幅に向上します。"
                ),
                scope="macro",
            )
        )

    if "zero" in pad_modes:
        warnings.append(
            DiagnosticHint(
                severity="warn",
                code="ZERO_PAD_SEAM",
                title="Zero Padding による経度 0°/360° の継ぎ目リスク",
                message=(
                    "全球格子で Zero Padding を使うと、日付変更線付近に人工的な境界ノイズが現れます。"
                    "cylindrical（経度周期）または spherical（極越え反転）への変更を推奨します。"
                ),
                scope="subgraph",
            )
        )
    elif "cylindrical" in pad_modes:
        warnings.append(
            DiagnosticHint(
                severity="info",
                code="CYLINDRICAL_PAD",
                title="経度周期パディング使用中",
                message="経度 0°/360° は連続していますが、北極・南極の極越えは spherical にするとより物理的です。",
                scope="subgraph",
            )
        )

    if len(dataset.variables) == 1 and dataset.variables[0] == "Z500":
        if dataset.history_steps == 1:
            warnings.append(
                DiagnosticHint(
                    severity="info",
                    code="Z500_HISTORY1",
                    title="Z500 単体 × 1時刻入力",
                    message=(
                        "風速場 (U/V) がない状態で 1 時刻のみ入力すると、トラフの移動速度を推定しづらくなります。"
                        "History Steps = 2 にするか T850 / U500 / V500 の追加を試してみてください。"
                    ),
                    scope="dataset",
                )
            )
        else:
            warnings.append(
                DiagnosticHint(
                    severity="info",
                    code="Z500_ONLY_LIMIT",
                    title="Z500 単体の物理的上限",
                    message=(
                        "順圧ロスビー波の東進を学ぶ入門設定として最適です。T850 や U/V500 を加えると"
                        "傾圧不安定（低気圧発達）を捉えられるようになり、2〜5日先の精度が伸びます。"
                    ),
                    scope="dataset",
                )
            )

    # Resolution & ViT patch_size / odd-latitude diagnostics
    res_spec = get_resolution_spec(dataset.resolution)
    lat_size = int(res_spec["lat_size"])
    lon_size = int(res_spec["lon_size"])
    rec_ps = int(res_spec["recommended_patch_size"])
    rec_tok = math.ceil(lat_size / rec_ps) * math.ceil(lon_size / rec_ps)

    all_scoped_nodes: list[tuple[str, NodeSpec, dict[str, TensorShapeInfo]]] = [
        ("macro", n, macro_node_shapes.get(n.id, {})) for n in ir.macro_graph.nodes
    ]
    for sg_ref, sg in ir.subgraphs.items():
        if sg_ref not in referenced_refs:
            continue
        for n in sg.nodes:
            all_scoped_nodes.append((sg_ref, n, sg_node_shapes.get(sg_ref, {}).get(n.id, {})))

    odd_pad_triggered = False
    vit_warn_emitted = False
    for sc, n, shapes_map in all_scoped_nodes:
        if n.op == "PatchEmbed":
            ps = max(1, int(n.params.get("patch_size", 2)))
            out_sh = shapes_map.get("out")
            n_tok = out_sh.dims[1] if (out_sh is not None and out_sh.domain == "Tokens") else (
                math.ceil(lat_size / ps) * math.ceil(lon_size / ps)
            )
            if (lat_size % ps != 0) or (lon_size % ps != 0):
                odd_pad_triggered = True
            if not vit_warn_emitted:
                if n_tok >= 2048:
                    warnings.append(
                        DiagnosticHint(
                            severity="warn",
                            code="VIT_TOKEN_EXPLOSION",
                            title=f"ViT トークン数が過大です ({n_tok:,} tokens)",
                            message=(
                                f"{lon_size}×{lat_size} 格子で patch_size={ps} を使うとトークン数が {n_tok:,} になり、"
                                f"Self-Attention (O(N²)) の計算量・VRAM が急増します。"
                                f"patch_size={rec_ps}（約 {rec_tok:,} tokens）への変更を強く推奨します。"
                            ),
                            scope=sc,
                            node_id=n.id,
                        )
                    )
                    vit_warn_emitted = True
                elif n_tok > 1024 and ps < rec_ps:
                    warnings.append(
                        DiagnosticHint(
                            severity="warn",
                            code="VIT_PATCH_RECOMMEND",
                            title=f"ViT は patch_size={rec_ps} を推奨 ({n_tok:,} tokens)",
                            message=(
                                f"{lon_size}×{lat_size} 格子で patch_size={ps} を使うと {n_tok:,} tokens になります。"
                                f"patch_size={rec_ps}（{rec_tok:,} tokens）にすると精度と速度のバランスが良好です。"
                            ),
                            scope=sc,
                            node_id=n.id,
                        )
                    )
                    vit_warn_emitted = True
        elif n.op == "GridToTokens":
            out_sh = shapes_map.get("out")
            n_tok = out_sh.dims[1] if (out_sh is not None and out_sh.domain == "Tokens") else (lat_size * lon_size)
            if not vit_warn_emitted and n_tok >= 2048:
                warnings.append(
                    DiagnosticHint(
                        severity="warn",
                        code="VIT_TOKEN_EXPLOSION",
                        title=f"GridToTokens のトークン数が過大です ({n_tok:,} tokens)",
                        message=(
                            f"GridToTokens が {n_tok:,} tokens を出力しています。"
                            f"後段に MultiHeadSelfAttention がある場合は O(N²) の計算量・VRAM が急増するため、"
                            f"手前に GridDownsample を挟むことを推奨します。"
                        ),
                        scope=sc,
                        node_id=n.id,
                    )
                )
                vit_warn_emitted = True
        elif n.op == "GridToMesh":
            lvl = max(1, min(3, int(n.params.get("mesh_level", 2))))
            if lat_size >= 120 and lvl < 3:
                warnings.append(
                    DiagnosticHint(
                        severity="info",
                        code="GNN_MESH_LEVEL_RECOMMEND",
                        title=f"高解像度では正二十面体 Level 3 (642頂点) もおすすめ",
                        message=(
                            f"{lon_size}×{lat_size} 格子に対して現在 mesh_level={lvl}（{_ico_nodes(lvl)} 頂点）です。"
                            f"このまま高速に学習できますが、細かい総観スケールを表現したい場合は Level 3（642 頂点）へ上げることも検討してください。"
                        ),
                        scope=sc,
                        node_id=n.id,
                    )
                )
        elif n.op == "GridDownsample":
            scale = max(2, int(n.params.get("scale", 2)))
            if (lat_size % scale != 0) or (lon_size % scale != 0):
                odd_pad_triggered = True

    if odd_pad_triggered and (lat_size % 2 != 0):
        warnings.append(
            DiagnosticHint(
                severity="info",
                code="ODD_GRID_AUTOPAD",
                title=f"奇数緯度 ({lat_size}) の自動パディング有効",
                message=(
                    f"{lon_size}×{lat_size} ({res_spec['deg']}°) 格子の奇数緯度 {lat_size} 点を "
                    f"PatchEmbed / GridDownsample で自動パディングし、Unpatchify / GridUpsample / Head で元の {lat_size}×{lon_size} に自動復元します。"
                ),
                scope="macro",
            )
        )

    # Dynamic shape-based VRAM & ETA estimate (AMP fp16/bf16)
    eff_bs = max(1, min(512, int(batch_size)))
    eff_k_max = max(1, min(24, int(max_rollout_steps)))
    budget_detected = vram_budget_gb is not None and vram_budget_gb > 0
    budget_gb = round(float(vram_budget_gb), 2) if budget_detected else 15.0
    budget_label = f"実機 VRAM {budget_gb:.1f} GB" if budget_detected else f"Colab T4 相当 {budget_gb:.1f} GB 目安"

    param_mb = (total_params * 16) / (1024**2)  # weights + grads + AdamW states
    base_mb = param_mb + 320.0  # CUDA context + allocator overhead
    act_per_sample_mb = (total_act_bytes / (1024**2)) * 1.15
    est_vram_gb = round(max(0.4, (base_mb + act_per_sample_mb * eff_bs) / 1024.0), 2)
    est_rollout_vram_gb = round(
        max(est_vram_gb, (base_mb + act_per_sample_mb * eff_bs * eff_k_max) / 1024.0), 2
    )
    est_rollout_min_vram_gb = round(
        max(0.4, (base_mb + act_per_sample_mb * 1 * eff_k_max) / 1024.0), 2
    )

    warn_threshold_gb = budget_gb * 0.85
    hard_threshold_gb = budget_gb * 0.92

    if est_rollout_min_vram_gb >= hard_threshold_gb:
        step_desc = f"{eff_k_max}-step Rollout は" if eff_k_max > 1 else "1-step 学習でも"
        warnings.append(
            DiagnosticHint(
                severity="error",
                code="VRAM_ROLLOUT_IMPOSSIBLE",
                title=f"VRAM 限界超過: {step_desc} batch_size=1 でも完走できない見込み",
                message=(
                    f"最小の batch_size=1 でも推定約 {est_rollout_min_vram_gb:.1f} GB を要するため、"
                    f"{budget_label} では自動バッチ縮小でも OOM になり完走できない可能性が高いです。"
                    + ("Rollout ステップ数を減らすか、" if eff_k_max > 1 else "")
                    + "GridDownsample / PatchEmbed・層数/heads 削減でモデルを軽量化してください。"
                ),
                scope="macro",
            )
        )
    elif est_vram_gb >= warn_threshold_gb:
        warnings.append(
            DiagnosticHint(
                severity="warn",
                code="HIGH_VRAM_RISK",
                title=f"VRAM 消費が非常に大きい構成です (推定 {est_vram_gb:.1f} / {budget_gb:.1f} GB · B={eff_bs})",
                message=(
                    f"1-step・batch_size={eff_bs} 時点で推定 {est_vram_gb:.1f} GB を消費します（{budget_label}）。"
                    f"batch_size を下げるか、GridDownsample / PatchEmbed でトークン数を減らすことを推奨します"
                    f"（学習時は OOM 検知で自動バッチ縮小が働きます / B=1 最小目安: 約 {est_rollout_min_vram_gb:.1f} GB）。"
                ),
                scope="macro",
            )
        )
    elif eff_k_max > 1 and est_rollout_vram_gb >= warn_threshold_gb:
        warnings.append(
            DiagnosticHint(
                severity="warn",
                code="ROLLOUT_VRAM_CAUTION",
                title=f"{eff_k_max}-step Rollout 時に VRAM 上限を超過する見込み (約 {est_rollout_vram_gb:.1f} / {budget_gb:.1f} GB)",
                message=(
                    f"1-step (約 {est_vram_gb:.1f} GB) は収まりますが、最大 {eff_k_max}-step Rollout ステージでは "
                    f"batch_size={eff_bs} のままでは OOM になりやすく自動バッチ縮小が働く見込みです"
                    f"（batch_size=1 時は約 {est_rollout_min_vram_gb:.1f} GB のため完走は可能な見込み）。"
                ),
                scope="macro",
            )
        )

    years = max(1, dataset.train_end_year - dataset.start_year + 1)
    steps_per_year = 365 * (24 // dataset.step_hours)
    samples = years * steps_per_year
    t4_tflops = 18.0e12  # effective conservative throughput on T4 AMP
    est_epoch_sec = round(max(1.5, (samples * max(1, total_flops) * 3.0) / t4_tflops + 1.2), 1)

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        total_params=total_params,
        flops_per_sample=total_flops,
        estimated_vram_gb=est_vram_gb,
        estimated_vram_batch_size=eff_bs,
        estimated_rollout_vram_gb=est_rollout_vram_gb,
        estimated_rollout_min_vram_gb=est_rollout_min_vram_gb,
        estimated_max_rollout_steps=eff_k_max,
        vram_budget_gb=budget_gb,
        vram_budget_detected=budget_detected,
        estimated_t4_epoch_sec=est_epoch_sec,
        ln_style=overall_ln,
        head_mode=head_mode,
        pad_modes=sorted(set(pad_modes)),
        has_global_skip=has_global_skip,
        macro_node_shapes=macro_node_shapes,
        macro_edge_shapes=macro_edge_shapes,
        subgraph_node_shapes=sg_node_shapes,
        subgraph_edge_shapes=sg_edge_shapes,
        node_diagnostics=node_diags,
        subgraph_params=sg_params,
    )
