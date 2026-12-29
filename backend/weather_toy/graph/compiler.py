"""Dynamic ModelIR -> PyTorch nn.Module compiler, autoregressive rollout, and real dry-run."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
import torch.nn as nn

from .ops import (
    CircularConv2d,
    ForecastHead,
    GridDownsample,
    GridToMesh,
    GridToTokens,
    GridUpsample,
    GroupNormCL,
    LayerScaleAdd,
    MLP,
    MeshGraphConv,
    MeshToGrid,
    MultiHeadSelfAttention,
    PatchEmbed,
    RMSNorm,
    SpectralConv2d,
    TokensToGrid,
    Unpatchify,
    infer_icosahedron_level,
)
from .schema import (
    LAT_SIZE,
    LON_SIZE,
    DatasetConfig,
    GraphSpec,
    ModelIR,
    NodeSpec,
    TensorShapeInfo,
    _topo_sort,
    validate_and_infer,
)


def _align_grid_pair(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if a.ndim == 4 and b.ndim == 4 and a.shape[1:3] != b.shape[1:3]:
        h = min(a.shape[1], b.shape[1])
        w = min(a.shape[2], b.shape[2])
        return a[:, :h, :w, :], b[:, :h, :w, :]
    return a, b


def _build_primitive_module(
    node: NodeSpec,
    in_dim: int,
    out_dim: int,
    c_prog: int,
    lat_size: int = LAT_SIZE,
    lon_size: int = LON_SIZE,
    tendency_scale: list[float] | None = None,
    in_shape: TensorShapeInfo | None = None,
    out_shape: TensorShapeInfo | None = None,
) -> nn.Module | None:
    op = node.op
    p = node.params
    if op in ("WeatherInput", "Input", "Output", "Add", "Concat"):
        return None
    if op == "PatchEmbed":
        in_h = in_shape.dims[1] if (in_shape is not None and in_shape.domain == "Grid") else lat_size
        in_w = in_shape.dims[2] if (in_shape is not None and in_shape.domain == "Grid") else lon_size
        return PatchEmbed(
            in_dim=in_dim,
            embed_dim=int(p.get("embed_dim", 128)),
            patch_size=int(p.get("patch_size", 2)),
            lat=in_h,
            lon=in_w,
            pos_embed=str(p.get("pos_embed", "sin2d")),
        )
    if op == "Unpatchify":
        return Unpatchify(
            in_dim=in_dim,
            out_dim=int(p.get("out_dim", out_dim)),
            patch_size=int(p.get("patch_size", 2)),
            lat=lat_size,
            lon=lon_size,
        )
    if op == "GridToTokens":
        in_h = in_shape.dims[1] if (in_shape is not None and in_shape.domain == "Grid") else lat_size
        in_w = in_shape.dims[2] if (in_shape is not None and in_shape.domain == "Grid") else lon_size
        return GridToTokens(
            dim=in_dim,
            lat=in_h,
            lon=in_w,
            pos_embed=str(p.get("pos_embed", "sin2d")),
        )
    if op == "TokensToGrid":
        out_h = out_shape.dims[1] if (out_shape is not None and out_shape.domain == "Grid") else lat_size
        out_w = out_shape.dims[2] if (out_shape is not None and out_shape.domain == "Grid") else lon_size
        return TokensToGrid(lat=out_h, lon=out_w)
    if op == "GridToMesh":
        in_h = in_shape.dims[1] if (in_shape is not None and in_shape.domain == "Grid") else lat_size
        in_w = in_shape.dims[2] if (in_shape is not None and in_shape.domain == "Grid") else lon_size
        return GridToMesh(
            in_dim=in_dim,
            embed_dim=int(p.get("embed_dim", 128)),
            mesh_level=int(p.get("mesh_level", 2)),
            k_neighbors=int(p.get("k_neighbors", 3)),
            lat=in_h,
            lon=in_w,
        )
    if op == "MeshGraphConv":
        lvl = (
            infer_icosahedron_level(in_shape.dims[1])
            if (in_shape is not None and in_shape.domain == "Mesh")
            else int(p.get("mesh_level", 2))
        )
        return MeshGraphConv(
            dim=in_dim,
            mesh_level=lvl,
            multimesh=bool(p.get("multimesh", True)),
            aggr=str(p.get("aggr", "mean")),
        )
    if op == "MeshToGrid":
        lvl = (
            infer_icosahedron_level(in_shape.dims[1])
            if (in_shape is not None and in_shape.domain == "Mesh")
            else int(p.get("mesh_level", 2))
        )
        return MeshToGrid(
            in_dim=in_dim,
            out_dim=int(p.get("out_dim", out_dim)),
            mesh_level=lvl,
            k_neighbors=int(p.get("k_neighbors", 3)),
            lat=lat_size,
            lon=lon_size,
        )
    if op == "GridDownsample":
        return GridDownsample(in_dim, int(p.get("out_dim", in_dim)), scale=int(p.get("scale", 2)))
    if op == "GridUpsample":
        return GridUpsample(
            in_dim,
            int(p.get("out_dim", in_dim)),
            scale=int(p.get("scale", 2)),
            max_lat=lat_size,
            max_lon=lon_size,
        )
    if op == "LayerNorm":
        return nn.LayerNorm(in_dim, eps=float(p.get("eps", 1e-5)))
    if op == "RMSNorm":
        return RMSNorm(in_dim, eps=float(p.get("eps", 1e-6)))
    if op == "GroupNorm":
        return GroupNormCL(in_dim, groups=int(p.get("groups", 8)))
    if op == "Activation":
        act = str(p.get("act", "gelu")).lower()
        if act == "silu":
            return nn.SiLU()
        if act == "relu":
            return nn.ReLU()
        if act == "tanh":
            return nn.Tanh()
        return nn.GELU()
    if op == "Dropout":
        return nn.Dropout(p=max(0.0, min(0.8, float(p.get("p", 0.1)))))
    if op == "MultiHeadSelfAttention":
        return MultiHeadSelfAttention(
            in_dim, heads=int(p.get("heads", 4)), dropout=float(p.get("dropout", 0.0))
        )
    if op == "CircularConv2d":
        return CircularConv2d(
            in_dim,
            int(p.get("out_dim", in_dim)),
            kernel_size=int(p.get("kernel_size", 3)),
            pad_mode=str(p.get("pad_mode", "spherical")),
            dilation=int(p.get("dilation", 1)),
            depthwise=bool(p.get("depthwise", False)),
        )
    if op == "SpectralConv2d":
        return SpectralConv2d(
            in_dim,
            modes_lat=int(p.get("modes_lat", 12)),
            modes_lon=int(p.get("modes_lon", 20)),
        )
    if op == "MLP":
        return MLP(
            in_dim,
            int(p.get("out_dim", in_dim)),
            ratio=float(p.get("ratio", 4.0)),
            act=str(p.get("act", "gelu")),
        )
    if op == "Linear":
        return nn.Linear(in_dim, int(p.get("out_dim", in_dim)))
    if op == "LayerScaleAdd":
        return LayerScaleAdd(in_dim, init_value=float(p.get("init_value", 1e-2)))
    if op == "ForecastHead":
        return ForecastHead(
            in_dim,
            c_prog,
            mode=str(p.get("mode", "residual_diff_norm")),
            tendency_scale=tendency_scale,
        )
    raise ValueError(f"Unsupported op for dynamic compilation: {op}")


class CompiledSubgraph(nn.Module):
    """Dynamically executes a validated subgraph DAG."""

    def __init__(
        self,
        ref: str,
        graph: GraphSpec,
        node_shapes: dict[str, dict[str, TensorShapeInfo]],
        c_prog: int,
        lat_size: int = LAT_SIZE,
        lon_size: int = LON_SIZE,
    ) -> None:
        super().__init__()
        self.ref = ref
        order, errs = _topo_sort(graph, ref)
        if errs:
            raise ValueError("; ".join(errs))
        self.order = order
        self.incoming: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for e in graph.edges:
            self.incoming[e.target].append((e.source, e.source_handle, e.target_handle))

        self.ops = nn.ModuleDict()
        for node in order:
            preds = self.incoming.get(node.id, [])
            in_dim = 1
            in_sh: TensorShapeInfo | None = None
            if preds:
                src_id, src_h, _ = preds[0]
                sh = node_shapes.get(src_id, {}).get(src_h) or node_shapes.get(src_id, {}).get("out")
                if sh is not None:
                    in_sh = sh
                    in_dim = sh.dims[-1]
            out_sh = node_shapes.get(node.id, {}).get("out")
            out_dim = out_sh.dims[-1] if out_sh is not None else in_dim
            mod = _build_primitive_module(
                node,
                in_dim,
                out_dim,
                c_prog,
                lat_size=lat_size,
                lon_size=lon_size,
                in_shape=in_sh,
                out_shape=out_sh,
            )
            if mod is not None:
                self.ops[node.id] = mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        env: dict[str, torch.Tensor] = {}
        last = x
        for node in self.order:
            preds = self.incoming.get(node.id, [])
            if node.op == "Input":
                env[node.id] = x
                last = x
            elif node.op == "Output":
                last = env[preds[0][0]] if preds else last
                env[node.id] = last
            elif node.op == "Add":
                a_src = next((p[0] for p in preds if p[2] == "a"), preds[0][0])
                b_src = next((p[0] for p in preds if p[2] == "b"), preds[1][0])
                ta, tb = _align_grid_pair(env[a_src], env[b_src])
                last = ta + tb
                env[node.id] = last
            elif node.op == "LayerScaleAdd":
                a_src = next((p[0] for p in preds if p[2] == "a"), preds[0][0])
                b_src = next((p[0] for p in preds if p[2] == "b"), preds[1][0])
                ta, tb = _align_grid_pair(env[a_src], env[b_src])
                last = self.ops[node.id](ta, tb)
                env[node.id] = last
            elif node.op == "Concat":
                a_src = next((p[0] for p in preds if p[2] == "a"), preds[0][0])
                b_src = next((p[0] for p in preds if p[2] == "b"), preds[1][0])
                ta, tb = _align_grid_pair(env[a_src], env[b_src])
                last = torch.cat([ta, tb], dim=-1)
                env[node.id] = last
            else:
                src = env[preds[0][0]] if preds else last
                last = self.ops[node.id](src)
                env[node.id] = last
        return last


class CompiledWeatherModel(nn.Module):
    """Top-level dynamically compiled EPD model from ModelIR."""

    def __init__(
        self,
        ir: ModelIR,
        dataset_cfg: DatasetConfig,
        tendency_scale: list[float] | None = None,
    ) -> None:
        super().__init__()
        val = validate_and_infer(ir, dataset_cfg)
        if not val.valid:
            raise ValueError("Invalid ModelIR: " + "; ".join(val.errors))

        self.ir_name = ir.name
        self.resolution = dataset_cfg.resolution
        self.lat_size, self.lon_size = dataset_cfg.grid_shape()
        self.c_prog = max(1, len(dataset_cfg.variables))
        self.history_steps = dataset_cfg.history_steps
        self.static_features = dataset_cfg.resolved_static_features()
        self.forcing_features = dataset_cfg.resolved_forcing_features()
        self.use_static = len(self.static_features) > 0
        self.use_forcing = len(self.forcing_features) > 0
        self.validation = val

        order, _ = _topo_sort(ir.macro_graph, "macro")
        self.order = order
        self.incoming: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for e in ir.macro_graph.edges:
            self.incoming[e.target].append((e.source, e.source_handle, e.target_handle))

        self.modules_map = nn.ModuleDict()
        self.repeat_counts: dict[str, int] = {}
        self.repeat_shared: dict[str, bool] = {}

        for node in order:
            preds = self.incoming.get(node.id, [])
            in_dim = self.c_prog
            in_sh: TensorShapeInfo | None = None
            if preds:
                primary_pred = (
                    next((p for p in preds if p[2] in ("delta", "in")), preds[0])
                    if node.op == "ForecastHead"
                    else preds[0]
                )
                s_id, s_h, _ = primary_pred
                sh = val.macro_node_shapes.get(s_id, {}).get(s_h) or val.macro_node_shapes.get(s_id, {}).get("out")
                if sh is not None:
                    in_sh = sh
                    in_dim = sh.dims[-1]

            if node.op == "Subgraph":
                ref = str(node.params.get("ref", ""))
                self.modules_map[node.id] = CompiledSubgraph(
                    ref,
                    ir.subgraphs[ref],
                    val.subgraph_node_shapes.get(ref, {}),
                    self.c_prog,
                    lat_size=self.lat_size,
                    lon_size=self.lon_size,
                )
            elif node.op == "RepeatBlock":
                ref = str(node.params.get("ref", ""))
                rep = max(1, int(node.params.get("repeat", 1)))
                share = bool(node.params.get("share_weights", False))
                self.repeat_counts[node.id] = rep
                self.repeat_shared[node.id] = share
                if share:
                    self.modules_map[node.id] = CompiledSubgraph(
                        ref,
                        ir.subgraphs[ref],
                        val.subgraph_node_shapes.get(ref, {}),
                        self.c_prog,
                        lat_size=self.lat_size,
                        lon_size=self.lon_size,
                    )
                else:
                    self.modules_map[node.id] = nn.ModuleList(
                        [
                            CompiledSubgraph(
                                ref,
                                ir.subgraphs[ref],
                                val.subgraph_node_shapes.get(ref, {}),
                                self.c_prog,
                                lat_size=self.lat_size,
                                lon_size=self.lon_size,
                            )
                            for _ in range(rep)
                        ]
                    )
            else:
                out_sh = val.macro_node_shapes.get(node.id, {}).get("out")
                out_dim = out_sh.dims[-1] if out_sh is not None else self.c_prog
                mod = _build_primitive_module(
                    node,
                    in_dim,
                    out_dim,
                    self.c_prog,
                    lat_size=self.lat_size,
                    lon_size=self.lon_size,
                    tendency_scale=tendency_scale,
                    in_shape=in_sh,
                    out_shape=out_sh,
                )
                if mod is not None:
                    self.modules_map[node.id] = mod

    def forward(self, x: torch.Tensor, prog_last: torch.Tensor | None = None) -> torch.Tensor:
        env: dict[tuple[str, str], torch.Tensor] = {}
        last = x
        head_out: torch.Tensor | None = None
        for node in self.order:
            preds = self.incoming.get(node.id, [])
            if node.op == "WeatherInput":
                env[(node.id, "x")] = x
                env[(node.id, "out")] = x
                if prog_last is not None:
                    base = prog_last
                else:
                    end_ch = self.history_steps * self.c_prog
                    start_ch = (self.history_steps - 1) * self.c_prog
                    base = x[..., start_ch:end_ch] if x.shape[-1] >= end_ch else x[..., : self.c_prog]
                env[(node.id, "prog_last")] = base
                last = x
            elif node.op == "RepeatBlock":
                src = env[(preds[0][0], preds[0][1])]
                h = src
                if self.repeat_shared[node.id]:
                    blk = self.modules_map[node.id]
                    for _ in range(self.repeat_counts[node.id]):
                        h = blk(h)
                else:
                    for blk in self.modules_map[node.id]:  # type: ignore[union-attr]
                        h = blk(h)
                env[(node.id, "out")] = h
                last = h
            elif node.op == "ForecastHead":
                d_p = next((p for p in preds if p[2] in ("delta", "in")), preds[0])
                b_p = next((p for p in preds if p[2] == "base"), None)
                delta = env[(d_p[0], d_p[1])]
                base = env[(b_p[0], b_p[1])] if b_p is not None else None
                last = self.modules_map[node.id](delta, base=base)
                head_out = last
                env[(node.id, "out")] = last
            elif node.op == "Add":
                a_p = next((p for p in preds if p[2] == "a"), preds[0])
                b_p = next((p for p in preds if p[2] == "b"), preds[1])
                ta, tb = _align_grid_pair(env[(a_p[0], a_p[1])], env[(b_p[0], b_p[1])])
                last = ta + tb
                env[(node.id, "out")] = last
            elif node.op == "LayerScaleAdd":
                a_p = next((p for p in preds if p[2] == "a"), preds[0])
                b_p = next((p for p in preds if p[2] == "b"), preds[1])
                ta, tb = _align_grid_pair(env[(a_p[0], a_p[1])], env[(b_p[0], b_p[1])])
                last = self.modules_map[node.id](ta, tb)
                env[(node.id, "out")] = last
            elif node.op == "Concat":
                a_p = next((p for p in preds if p[2] == "a"), preds[0])
                b_p = next((p for p in preds if p[2] == "b"), preds[1])
                ta, tb = _align_grid_pair(env[(a_p[0], a_p[1])], env[(b_p[0], b_p[1])])
                last = torch.cat([ta, tb], dim=-1)
                env[(node.id, "out")] = last
            else:
                src = env[(preds[0][0], preds[0][1])]
                last = self.modules_map[node.id](src)
                env[(node.id, "out")] = last
        return head_out if head_out is not None else last

    def assemble_input(
        self,
        hist_norm: torch.Tensor,
        static_grid: torch.Tensor | None,
        forcing_step: torch.Tensor | None,
    ) -> torch.Tensor:
        """Build [B, Lat, Lon, C_total] from hist_norm [B, H, Lat, Lon, C_prog], static [Lat, Lon, C_s], forcing [B, C_f] or [B, Lat, Lon, C_f]."""
        b, h, lat, lon, _c = hist_norm.shape
        parts: list[torch.Tensor] = [hist_norm[:, i] for i in range(h)]
        if self.use_static and static_grid is not None and static_grid.shape[-1] > 0:
            parts.append(static_grid.unsqueeze(0).expand(b, -1, -1, -1))
        if self.use_forcing and forcing_step is not None and forcing_step.shape[-1] > 0:
            if forcing_step.ndim == 2:
                parts.append(forcing_step[:, None, None, :].expand(b, lat, lon, -1))
            else:
                parts.append(forcing_step)
        return torch.cat(parts, dim=-1)

    def rollout(
        self,
        hist_norm: torch.Tensor,
        static_grid: torch.Tensor | None,
        forcings_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Autoregressively predict K steps.

        Args:
            hist_norm: [B, H, Lat, Lon, C_prog]
            static_grid: [Lat, Lon, C_s] or None
            forcings_seq: [B, K, C_f] or [B, K, Lat, Lon, C_f]
        Returns:
            preds: [B, K, Lat, Lon, C_prog]
        """
        k_steps = forcings_seq.shape[1]
        cur_hist = hist_norm
        preds: list[torch.Tensor] = []
        for s in range(k_steps):
            x = self.assemble_input(cur_hist, static_grid, forcings_seq[:, s])
            prog_last = cur_hist[:, -1]
            y = self.forward(x, prog_last=prog_last)
            preds.append(y)
            if self.history_steps == 1:
                cur_hist = y.unsqueeze(1)
            else:
                cur_hist = torch.cat([cur_hist[:, 1:], y.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)


def compile_model(
    ir: ModelIR,
    dataset_cfg: DatasetConfig,
    stats: dict[str, Any] | None = None,
) -> CompiledWeatherModel:
    tendency_scale: list[float] | None = None
    if stats is not None and "std" in stats and "diff_std" in stats:
        # In normalized space, normalized delta has std = diff_std / std
        tendency_scale = [
            float(ds) / max(1e-5, float(s))
            for ds, s in zip(stats["diff_std"], stats["std"])
        ]
    return CompiledWeatherModel(ir, dataset_cfg, tendency_scale=tendency_scale)


def real_dry_run(ir: ModelIR, dataset_cfg: DatasetConfig) -> dict[str, Any]:
    """Run an actual 1-batch forward + backward pass on CPU to verify shapes and gradient norms."""
    model = compile_model(ir, dataset_cfg)
    model.train()
    lat_size, lon_size = dataset_cfg.grid_shape()
    c_prog = max(1, len(dataset_cfg.variables))
    c_tot = (
        c_prog * dataset_cfg.history_steps
        + dataset_cfg.static_channel_count()
        + dataset_cfg.forcing_channel_count()
    )
    x = torch.randn(2, lat_size, lon_size, c_tot)
    base = torch.randn(2, lat_size, lon_size, c_prog)
    y = model(x, prog_last=base)
    loss = y.pow(2).mean()
    loss.backward()

    grad_norms: dict[str, float] = {}
    has_nan = bool(torch.isnan(y).any().item())
    for name, p in model.named_parameters():
        if p.grad is not None:
            gn = float(p.grad.detach().norm().item())
            if gn != gn:  # NaN
                has_nan = True
            top = name.split(".")[1] if "." in name else name
            grad_norms[top] = round(max(grad_norms.get(top, 0.0), gn), 4)

    return {
        "torch_verified": True,
        "output_shape": list(y.shape),
        "actual_params": sum(p.numel() for p in model.parameters()),
        "has_nan": has_nan,
        "module_grad_norms": grad_norms,
    }
