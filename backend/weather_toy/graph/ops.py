"""Pure PyTorch Channel-Last operator library for AtmosToy Studio (zero PyG / C++ deps)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class GroupNormCL(nn.Module):
    """Channel-Last wrapper around nn.GroupNorm."""

    def __init__(self, dim: int, groups: int = 8, eps: float = 1e-5) -> None:
        super().__init__()
        g = max(1, min(groups, dim))
        while dim % g != 0:
            g -= 1
        self.gn = nn.GroupNorm(g, dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            return self.gn(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.gn(x.transpose(1, 2)).transpose(1, 2)


class LayerScaleAdd(nn.Module):
    def __init__(self, dim: int, init_value: float = 1e-2) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), float(init_value)))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + self.gamma * b


class PatchEmbed(nn.Module):
    def __init__(
        self,
        in_dim: int,
        embed_dim: int,
        patch_size: int = 2,
        lat: int = 32,
        lon: int = 64,
        pos_embed: str = "sin2d",
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.lat = lat
        self.lon = lon
        self.grid_h = math.ceil(lat / patch_size)
        self.grid_w = math.ceil(lon / patch_size)
        self.proj = nn.Linear(patch_size * patch_size * in_dim, embed_dim)
        self.pos_mode = pos_embed
        if pos_embed == "learned":
            self.pos = nn.Parameter(torch.zeros(1, self.grid_h * self.grid_w, embed_dim))
            nn.init.trunc_normal_(self.pos, std=0.02)
        elif pos_embed == "sin2d":
            self.register_buffer("pos", self._build_sin2d(self.grid_h, self.grid_w, embed_dim))
        else:
            self.pos = None

    @staticmethod
    def _build_sin2d(h: int, w: int, dim: int) -> torch.Tensor:
        half = max(2, dim // 2)
        y = torch.linspace(0.0, 1.0, h)[:, None]
        x = torch.arange(w, dtype=torch.float32)[None, :] / max(1, w)
        n_freqs = max(1, half // 2)
        lat_freqs = torch.exp(torch.linspace(0.0, math.log(16.0), n_freqs))
        lon_freqs = torch.arange(1, n_freqs + 1, dtype=torch.float32)
        yy = y[..., None] * lat_freqs * 2.0 * math.pi
        xx = x[..., None] * lon_freqs * 2.0 * math.pi
        pe_y = torch.cat([yy.sin(), yy.cos()], dim=-1).expand(h, w, -1)
        pe_x = torch.cat([xx.sin(), xx.cos()], dim=-1).expand(h, w, -1)
        pe = torch.cat([pe_y, pe_x], dim=-1).reshape(1, h * w, -1)
        if pe.shape[-1] < dim:
            pe = F.pad(pe, (0, dim - pe.shape[-1]))
        return pe[..., :dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        p = self.patch_size
        pad_h = (p - (h % p)) % p
        pad_w = (p - (w % p)) % p
        if pad_h > 0 or pad_w > 0:
            z = x.permute(0, 3, 1, 2)
            if pad_w > 0:
                z = F.pad(z, (0, pad_w, 0, 0), mode="circular")
            if pad_h > 0:
                z = F.pad(z, (0, 0, 0, pad_h), mode="replicate")
            x = z.permute(0, 2, 3, 1)
            h += pad_h
            w += pad_w
        x = x.reshape(b, h // p, p, w // p, p, c).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(b, (h // p) * (w // p), p * p * c)
        tok = self.proj(x)
        return tok + self.pos if self.pos is not None else tok


class Unpatchify(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, patch_size: int = 2, lat: int = 32, lon: int = 64
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.lat = lat
        self.lon = lon
        self.grid_h = math.ceil(lat / patch_size)
        self.grid_w = math.ceil(lon / patch_size)
        self.out_dim = out_dim
        self.proj = nn.Linear(in_dim, patch_size * patch_size * out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _n, _d = x.shape
        p = self.patch_size
        x = self.proj(x).reshape(b, self.grid_h, self.grid_w, p, p, self.out_dim)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, self.grid_h * p, self.grid_w * p, self.out_dim)
        if x.shape[1] != self.lat or x.shape[2] != self.lon:
            x = x[:, : self.lat, : self.lon, :].contiguous()
        return x


class GridToTokens(nn.Module):
    """Pure reshape Grid [B, H, W, D] -> Tokens [B, H*W, D] with optional 2D pos_embed."""

    def __init__(
        self,
        dim: int,
        lat: int = 32,
        lon: int = 64,
        pos_embed: str = "sin2d",
    ) -> None:
        super().__init__()
        self.lat = lat
        self.lon = lon
        self.pos_mode = pos_embed
        if pos_embed == "learned":
            self.pos = nn.Parameter(torch.zeros(1, lat * lon, dim))
            nn.init.trunc_normal_(self.pos, std=0.02)
        elif pos_embed == "sin2d":
            self.register_buffer("pos", PatchEmbed._build_sin2d(lat, lon, dim))
        else:
            self.pos = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        tok = x.reshape(b, h * w, c)
        if self.pos is not None and self.pos.shape[1] == h * w:
            return tok + self.pos
        return tok


class TokensToGrid(nn.Module):
    """Pure reshape Tokens [B, H*W, D] -> Grid [B, H, W, D]."""

    def __init__(self, lat: int = 32, lon: int = 64) -> None:
        super().__init__()
        self.lat = lat
        self.lon = lon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        if n != self.lat * self.lon:
            raise ValueError(
                f"TokensToGrid expected {self.lat * self.lon} tokens ({self.lat}x{self.lon}), got {n}"
            )
        return x.reshape(b, self.lat, self.lon, c)


def spherical_pad_2d(x_nchw: torch.Tensor, pad: int, mode: str = "spherical") -> torch.Tensor:
    if pad == 0:
        return x_nchw
    if mode == "zero":
        return F.pad(x_nchw, (pad, pad, pad, pad), mode="constant", value=0.0)
    # Periodic longitude wrap (0 deg <-> 360 deg), safe even if pad >= W on tiny downsampled grids
    x = x_nchw
    rem_w = pad
    while rem_w > 0:
        step = min(rem_w, max(1, x.shape[-1] - 1))
        x = F.pad(x, (step, step, 0, 0), mode="circular")
        rem_w -= step
    if mode == "cylindrical" or pad > x.shape[2]:
        return F.pad(x, (0, 0, pad, pad), mode="replicate")
    # Spherical pole-crossing wrap: roll longitude by 180 deg across north & south poles
    half_lon = x.shape[-1] // 2
    north = torch.roll(x[:, :, :pad, :].flip(dims=[2]), shifts=half_lon, dims=-1)
    south = torch.roll(x[:, :, -pad:, :].flip(dims=[2]), shifts=half_lon, dims=-1)
    return torch.cat([north, x, south], dim=2)


class CircularConv2d(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        kernel_size: int = 3,
        pad_mode: str = "spherical",
        dilation: int = 1,
        depthwise: bool = False,
    ) -> None:
        super().__init__()
        self.dilation = max(1, int(dilation))
        self.depthwise = bool(depthwise)
        self.pad = (kernel_size // 2) * self.dilation
        self.pad_mode = pad_mode
        actual_out = in_dim if self.depthwise else out_dim
        groups = in_dim if self.depthwise else 1
        self.conv = nn.Conv2d(
            in_dim,
            actual_out,
            kernel_size=kernel_size,
            padding=0,
            dilation=self.dilation,
            groups=groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.permute(0, 3, 1, 2)
        z = spherical_pad_2d(z, self.pad, self.pad_mode)
        return self.conv(z).permute(0, 2, 3, 1)


class GridDownsample(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, scale: int = 2) -> None:
        super().__init__()
        self.scale = scale
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=scale, stride=scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.permute(0, 3, 1, 2)
        h, w = z.shape[2], z.shape[3]
        pad_h = (self.scale - (h % self.scale)) % self.scale
        pad_w = (self.scale - (w % self.scale)) % self.scale
        if pad_w > 0:
            z = F.pad(z, (0, pad_w, 0, 0), mode="circular")
        if pad_h > 0:
            z = F.pad(z, (0, 0, 0, pad_h), mode="replicate")
        return self.conv(z).permute(0, 2, 3, 1)


class GridUpsample(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        scale: int = 2,
        max_lat: int | None = None,
        max_lon: int | None = None,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.max_lat = max_lat
        self.max_lon = max_lon
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.permute(0, 3, 1, 2)
        out_h = z.shape[2] * self.scale
        out_w = z.shape[3] * self.scale
        if self.max_lat is not None and out_h > self.max_lat:
            out_h = self.max_lat
        if self.max_lon is not None and out_w > self.max_lon:
            out_w = self.max_lon
        z = F.interpolate(z, size=(out_h, out_w), mode="bilinear", align_corners=False)
        return self.proj(z.permute(0, 2, 3, 1))


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class SpectralConv2d(nn.Module):
    """AFNO/FNO-style 2D FFT spatial mixer (Channel-Last) with +/- lat modes and per-mode complex weights."""

    def __init__(self, dim: int, modes_lat: int = 12, modes_lon: int = 20) -> None:
        super().__init__()
        self.modes_lat = max(1, int(modes_lat))
        self.modes_lon = max(1, int(modes_lon))
        # Per-mode complex weights enable wavenumber-dependent phase shift / advection
        self.w_pos_real = nn.Parameter(torch.randn(self.modes_lat, self.modes_lon, dim) * 0.02 + 1.0)
        self.w_pos_imag = nn.Parameter(torch.randn(self.modes_lat, self.modes_lon, dim) * 0.02)
        self.w_neg_real = nn.Parameter(torch.randn(self.modes_lat, self.modes_lon, dim) * 0.02 + 1.0)
        self.w_neg_imag = nn.Parameter(torch.randn(self.modes_lat, self.modes_lon, dim) * 0.02)
        # Bias-free complex channel mixing avoids spurious DC / sinc spikes
        self.w_real = nn.Linear(dim, dim, bias=False)
        self.w_imag = nn.Linear(dim, dim, bias=False)

    def _mix_slice(
        self,
        sl: torch.Tensor,
        wr: torch.Tensor,
        wi: torch.Tensor,
    ) -> torch.Tensor:
        mr = sl.real * wr - sl.imag * wi
        mi = sl.real * wi + sl.imag * wr
        or_ = self.w_real(mr) - self.w_imag(mi)
        oi_ = self.w_real(mi) + self.w_imag(mr)
        return torch.complex(or_.float(), oi_.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from contextlib import nullcontext

        b, h, w, d = x.shape
        orig_dtype = x.dtype
        ctx = (
            torch.amp.autocast(device_type=x.device.type, enabled=False)
            if x.device.type in ("cuda", "cpu")
            else nullcontext()
        )
        with ctx:
            spec = torch.fft.rfft2(x.float(), dim=(1, 2), norm="ortho")
            w_f = spec.shape[2]
            ml_pos = min(self.modes_lat, (h + 1) // 2)
            ml_neg = min(self.modes_lat, h - ml_pos)
            mn = min(self.modes_lon, w_f)

            op = self._mix_slice(
                spec[:, :ml_pos, :mn, :],
                self.w_pos_real[:ml_pos, :mn],
                self.w_pos_imag[:ml_pos, :mn],
            )
            if ml_neg > 0:
                on = self._mix_slice(
                    spec[:, h - ml_neg :, :mn, :],
                    self.w_neg_real[:ml_neg, :mn],
                    self.w_neg_imag[:ml_neg, :mn],
                )
                mid_h = h - ml_pos - ml_neg
                if mid_h > 0:
                    mid = torch.zeros((b, mid_h, mn, d), device=x.device, dtype=op.dtype)
                    out_low = torch.cat([op, mid, on], dim=1)
                else:
                    out_low = torch.cat([op, on], dim=1)
            else:
                out_low = op

            pad_w = w_f - mn
            out = F.pad(out_low, (0, 0, 0, pad_w)) if pad_w > 0 else out_low
            y = torch.fft.irfft2(out, s=(h, w), dim=(1, 2), norm="ortho")
        return y.to(orig_dtype)


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, ratio: float = 4.0, act: str = "gelu") -> None:
        super().__init__()
        hidden = max(4, int(round(in_dim * ratio)))
        self.act_name = act
        self.fc1 = nn.Linear(in_dim, hidden * 2 if act == "swiglu" else hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        if self.act_name == "swiglu":
            u, v = h.chunk(2, dim=-1)
            h = F.silu(u) * v
        elif self.act_name == "silu":
            h = F.silu(h)
        else:
            h = F.gelu(h)
        return self.fc2(h)


def icosahedron_node_count(level: int) -> int:
    lvl = max(0, min(4, int(level)))
    return 10 * (4**lvl) + 2


def infer_icosahedron_level(num_nodes: int) -> int:
    for lvl in (0, 1, 2, 3, 4):
        if icosahedron_node_count(lvl) == num_nodes:
            return lvl
    raise ValueError(
        f"Unsupported icosahedral mesh vertex count {num_nodes} (expected 42, 162, or 642)."
    )


def local_tangent_edge_attr(
    src_xyz: torch.Tensor,
    dst_xyz: torch.Tensor,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute longitudinally equivariant edge features in the receiver's local ENU frame.

    Returns (edge_attr[..., 4], raw_chord_dist[..., 1]) where edge_attr is
    normalized (d_east, d_north, d_radial, chord_dist) / scale.
    """
    x, y, z = dst_xyz[..., 0], dst_xyz[..., 1], dst_xyz[..., 2]
    r_xy = torch.sqrt(x * x + y * y)
    safe_r = r_xy.clamp(min=1e-6)
    ex = torch.where(r_xy > 1e-6, -y / safe_r, torch.zeros_like(x))
    ey = torch.where(r_xy > 1e-6, x / safe_r, torch.ones_like(y))
    ez = torch.zeros_like(z)
    e_east = torch.stack([ex, ey, ez], dim=-1)
    e_north = torch.cross(dst_xyz, e_east, dim=-1)
    delta = src_xyz - dst_xyz
    d_east = (delta * e_east).sum(dim=-1, keepdim=True)
    d_north = (delta * e_north).sum(dim=-1, keepdim=True)
    d_rad = (delta * dst_xyz).sum(dim=-1, keepdim=True)
    dist = delta.norm(dim=-1, keepdim=True)
    norm_s = dist.max().clamp(min=1e-6) if scale is None else max(1e-6, float(scale))
    return torch.cat([d_east, d_north, d_rad, dist], dim=-1) / norm_s, dist


def build_icosahedron_mesh(
    level: int = 2,
    multimesh: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build unit-sphere subdivided icosahedral (multi-)mesh in pure PyTorch.

    Returns:
        mesh_xyz: [V, 3] unit-sphere coordinates
        src_idx:  [E] directed source vertex indices
        dst_idx:  [E] directed target vertex indices
        edge_attr:[E, 4] local tangent-frame features (d_east, d_north, d_radial, chord_dist)
    """
    lvl = max(1, min(3, int(level)))
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    raw_verts = [
        (-1.0, phi, 0.0), (1.0, phi, 0.0), (-1.0, -phi, 0.0), (1.0, -phi, 0.0),
        (0.0, -1.0, phi), (0.0, 1.0, phi), (0.0, -1.0, -phi), (0.0, 1.0, -phi),
        (phi, 0.0, -1.0), (phi, 0.0, 1.0), (-phi, 0.0, -1.0), (-phi, 0.0, 1.0),
    ]
    verts: list[tuple[float, float, float]] = []
    for vx, vy, vz in raw_verts:
        nrm = math.sqrt(vx * vx + vy * vy + vz * vz)
        verts.append((vx / nrm, vy / nrm, vz / nrm))

    faces: list[tuple[int, int, int]] = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]

    all_undir: set[tuple[int, int]] = set()
    mid_cache: dict[tuple[int, int], int] = {}

    def _midpoint(u: int, v: int) -> int:
        key = (u, v) if u < v else (v, u)
        cached = mid_cache.get(key)
        if cached is not None:
            return cached
        ux, uy, uz = verts[u]
        vx, vy, vz = verts[v]
        mx, my, mz = ux + vx, uy + vy, uz + vz
        nrm = math.sqrt(mx * mx + my * my + mz * mz)
        idx = len(verts)
        verts.append((mx / nrm, my / nrm, mz / nrm))
        mid_cache[key] = idx
        return idx

    for step in range(lvl + 1):
        cur_edges: set[tuple[int, int]] = set()
        for a, b, c in faces:
            cur_edges.add((a, b) if a < b else (b, a))
            cur_edges.add((b, c) if b < c else (c, b))
            cur_edges.add((c, a) if c < a else (a, c))
        if multimesh:
            all_undir.update(cur_edges)
        else:
            all_undir = cur_edges
        if step < lvl:
            next_faces: list[tuple[int, int, int]] = []
            for a, b, c in faces:
                ab = _midpoint(a, b)
                bc = _midpoint(b, c)
                ca = _midpoint(c, a)
                next_faces.append((a, ab, ca))
                next_faces.append((b, bc, ab))
                next_faces.append((c, ca, bc))
                next_faces.append((ab, bc, ca))
            faces = next_faces

    sorted_undir = sorted(all_undir)
    src_list: list[int] = []
    dst_list: list[int] = []
    for u, v in sorted_undir:
        src_list.append(u)
        dst_list.append(v)
        src_list.append(v)
        dst_list.append(u)

    mesh_xyz = torch.tensor(verts, dtype=torch.float32)
    src_idx = torch.tensor(src_list, dtype=torch.long)
    dst_idx = torch.tensor(dst_list, dtype=torch.long)
    edge_attr, _ = local_tangent_edge_attr(mesh_xyz[src_idx], mesh_xyz[dst_idx])
    return mesh_xyz, src_idx, dst_idx, edge_attr


def grid_unit_xyz(lat: int, lon: int) -> torch.Tensor:
    """Compute unit-sphere 3D Cartesian coordinates [lat*lon, 3] for an equiangular lat-lon grid (N->S matching ERA5Pack)."""
    if lat % 2 == 1:
        lats = torch.linspace(0.5 * math.pi, -0.5 * math.pi, lat, dtype=torch.float32)
    else:
        step = math.pi / lat
        lats = torch.linspace(0.5 * math.pi - 0.5 * step, -0.5 * math.pi + 0.5 * step, lat, dtype=torch.float32)
    lons = torch.arange(lon, dtype=torch.float32) * (2.0 * math.pi / lon)
    lat_g = lats[:, None].expand(lat, lon)
    lon_g = lons[None, :].expand(lat, lon)
    cos_lat = torch.cos(lat_g)
    x = cos_lat * torch.cos(lon_g)
    y = cos_lat * torch.sin(lon_g)
    z = torch.sin(lat_g)
    return torch.stack([x, y, z], dim=-1).reshape(lat * lon, 3)


class GridToMesh(nn.Module):
    """GraphCast-style bipartite encoder: Lat-Lon Grid [B, H, W, C] -> Icosahedral Mesh [B, V, D]."""

    def __init__(
        self,
        in_dim: int,
        embed_dim: int = 128,
        mesh_level: int = 2,
        k_neighbors: int = 3,
        lat: int = 32,
        lon: int = 64,
    ) -> None:
        super().__init__()
        self.mesh_level = max(1, min(3, int(mesh_level)))
        self.embed_dim = int(embed_dim)
        self.lat = int(lat)
        self.lon = int(lon)

        mesh_xyz, _, _, _ = build_icosahedron_mesh(self.mesh_level, multimesh=False)
        grid_xyz = grid_unit_xyz(self.lat, self.lon)
        num_nodes = mesh_xyz.shape[0]
        self.num_nodes = num_nodes
        k = max(1, min(int(k_neighbors), num_nodes))
        self.k_neighbors = k

        # Connect each grid cell to its k nearest icosahedral mesh vertices
        sim = grid_xyz @ mesh_xyz.T  # [G, V]
        _, topk_m = torch.topk(sim, k=k, dim=1)  # [G, k]
        g_idx = torch.arange(self.lat * self.lon, dtype=torch.long)[:, None].expand(-1, k).reshape(-1)
        m_idx = topk_m.reshape(-1)

        # Ensure every mesh vertex has at least 1 incoming grid edge
        in_deg = torch.bincount(m_idx, minlength=num_nodes)
        orphans = torch.nonzero(in_deg == 0, as_tuple=False).reshape(-1)
        if orphans.numel() > 0:
            nearest_g = torch.argmax(sim[:, orphans], dim=0)
            g_idx = torch.cat([g_idx, nearest_g], dim=0)
            m_idx = torch.cat([m_idx, orphans], dim=0)
            in_deg = torch.bincount(m_idx, minlength=num_nodes)

        edge_attr, dist = local_tangent_edge_attr(grid_xyz[g_idx], mesh_xyz[m_idx])
        d_scale = dist.mean().clamp(min=1e-3)
        inv_d = 1.0 / (dist.squeeze(-1) + 0.5 * d_scale)
        w_sum = torch.zeros(num_nodes, dtype=torch.float32)
        w_sum.index_add_(0, m_idx, inv_d)
        edge_weight = inv_d / w_sum[m_idx].clamp(min=1e-6)

        self.register_buffer("mesh_xyz", mesh_xyz)
        self.register_buffer("src_idx", g_idx)
        self.register_buffer("dst_idx", m_idx)
        self.register_buffer("edge_attr", edge_attr)
        self.register_buffer("edge_weight", edge_weight.reshape(1, -1, 1))

        self.grid_proj = nn.Linear(in_dim, self.embed_dim)
        self.edge_proj = nn.Linear(4, self.embed_dim * 2)
        nn.init.zeros_(self.edge_proj.bias)
        self.msg_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.mesh_pos_proj = nn.Linear(3, self.embed_dim)
        self.node_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        g = self.grid_proj(x.reshape(b, h * w, c))
        e_scale, e_shift = self.edge_proj(self.edge_attr).chunk(2, dim=-1)
        msg = self.msg_proj(
            F.silu(g[:, self.src_idx, :] * (1.0 + e_scale.unsqueeze(0)) + e_shift.unsqueeze(0))
        )
        msg = msg * self.edge_weight.to(msg.dtype)
        agg = torch.zeros(b, self.num_nodes, self.embed_dim, device=x.device, dtype=msg.dtype)
        agg.index_add_(1, self.dst_idx, msg)
        m_pos = self.mesh_pos_proj(self.mesh_xyz).unsqueeze(0)
        return self.node_proj(F.silu(agg + m_pos))


class MeshGraphConv(nn.Module):
    """Pure-PyTorch GraphCast-style multi-mesh message passing layer on [B, V, D]."""

    def __init__(
        self,
        dim: int,
        mesh_level: int = 2,
        multimesh: bool = True,
        aggr: str = "mean",
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.mesh_level = max(1, min(3, int(mesh_level)))
        self.multimesh = bool(multimesh)
        self.aggr = str(aggr) if str(aggr) in ("mean", "sum") else "mean"

        mesh_xyz, src_idx, dst_idx, edge_attr = build_icosahedron_mesh(
            self.mesh_level, multimesh=self.multimesh
        )
        num_nodes = mesh_xyz.shape[0]
        self.num_nodes = num_nodes
        in_deg = torch.bincount(dst_idx, minlength=num_nodes).float().clamp(min=1.0)
        deg_inv = (1.0 / in_deg).reshape(1, num_nodes, 1)

        self.register_buffer("src_idx", src_idx)
        self.register_buffer("dst_idx", dst_idx)
        self.register_buffer("edge_attr", edge_attr)
        self.register_buffer("deg_inv", deg_inv)

        # Factored edge MLP with FiLM directional conditioning in local ENU frame
        self.src_proj = nn.Linear(self.dim, self.dim)
        self.dst_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.edge_proj = nn.Linear(4, self.dim * 2)
        nn.init.zeros_(self.edge_proj.bias)
        self.msg_proj = nn.Linear(self.dim, self.dim)
        self.node_fc1 = nn.Linear(self.dim * 2, self.dim)
        self.node_fc2 = nn.Linear(self.dim, self.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, v, d = x.shape
        u = self.src_proj(x)
        w = self.dst_proj(x)
        e_scale, e_shift = self.edge_proj(self.edge_attr).chunk(2, dim=-1)
        base = u[:, self.src_idx, :] + w[:, self.dst_idx, :]
        msg = self.msg_proj(F.silu(base * (1.0 + e_scale.unsqueeze(0)) + e_shift.unsqueeze(0)))
        agg = torch.zeros(b, v, d, device=x.device, dtype=msg.dtype)
        agg.index_add_(1, self.dst_idx, msg)
        if self.aggr == "mean":
            agg = agg * self.deg_inv.to(msg.dtype)
        return self.node_fc2(F.silu(self.node_fc1(torch.cat([x, agg], dim=-1))))


class MeshToGrid(nn.Module):
    """GraphCast-style bipartite decoder: Icosahedral Mesh [B, V, D] -> Lat-Lon Grid [B, Lat, Lon, out_dim]."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 64,
        mesh_level: int = 2,
        k_neighbors: int = 3,
        lat: int = 32,
        lon: int = 64,
    ) -> None:
        super().__init__()
        self.mesh_level = max(1, min(3, int(mesh_level)))
        self.out_dim = int(out_dim)
        self.lat = int(lat)
        self.lon = int(lon)

        mesh_xyz, _, _, _ = build_icosahedron_mesh(self.mesh_level, multimesh=False)
        grid_xyz = grid_unit_xyz(self.lat, self.lon)
        num_nodes = mesh_xyz.shape[0]
        k = max(1, min(int(k_neighbors), num_nodes))
        self.k_neighbors = k

        sim = grid_xyz @ mesh_xyz.T  # [G, V]
        _, mesh_idx = torch.topk(sim, k=k, dim=1)  # [G, k]
        edge_attr, dist = local_tangent_edge_attr(
            mesh_xyz[mesh_idx],
            grid_xyz[:, None, :].expand(-1, k, -1),
        )  # [G, k, 4], [G, k, 1]
        d_scale = dist.mean().clamp(min=1e-3)
        inv_d = 1.0 / (dist.squeeze(-1) + 0.5 * d_scale)
        dist_weights = inv_d / inv_d.sum(dim=-1, keepdim=True)  # [G, k]

        self.register_buffer("mesh_idx", mesh_idx)
        self.register_buffer("edge_attr", edge_attr)
        self.register_buffer("dist_weights", dist_weights)

        self.mesh_proj = nn.Linear(in_dim, self.out_dim)
        self.edge_proj = nn.Linear(4, self.out_dim * 2)
        nn.init.zeros_(self.edge_proj.bias)
        self.out_proj = nn.Linear(self.out_dim, self.out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        u = self.mesh_proj(x)
        e_scale, e_shift = self.edge_proj(self.edge_attr).chunk(2, dim=-1)
        msg = F.silu(u[:, self.mesh_idx, :] * (1.0 + e_scale.unsqueeze(0)) + e_shift.unsqueeze(0))
        agg = (msg * self.dist_weights[None, :, :, None].to(msg.dtype)).sum(dim=2)
        return self.out_proj(agg).reshape(b, self.lat, self.lon, self.out_dim)


class ForecastHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_vars: int,
        mode: str = "residual_diff_norm",
        tendency_scale: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.proj = nn.Linear(in_dim, out_vars)
        # Initialize projection near zero for stable residual starts
        if mode != "direct":
            nn.init.normal_(self.proj.weight, std=0.01)
            nn.init.zeros_(self.proj.bias)
        scale = torch.tensor(tendency_scale, dtype=torch.float32) if tendency_scale else torch.ones(out_vars)
        self.register_buffer("tendency_scale", scale)

    def forward(self, delta: torch.Tensor, base: torch.Tensor | None = None) -> torch.Tensor:
        pred = self.proj(delta)
        if self.mode == "direct" or base is None:
            return pred
        if pred.ndim == 4 and base.ndim == 4 and pred.shape[1:3] != base.shape[1:3]:
            pred = pred[:, : base.shape[1], : base.shape[2], :]
        if self.mode == "residual_diff_norm":
            return base + pred * self.tendency_scale
        return base + pred
