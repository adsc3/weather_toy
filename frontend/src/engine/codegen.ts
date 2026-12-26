import { countForcingChannels, countStaticChannels, type DatasetConfig, type ModelIR } from '../types/modelIr';

export function buildFallbackPyTorchCode(ir: ModelIR, ds: DatasetConfig): string {
  const cProg = Math.max(1, ds.variables.length);
  const cTotal = cProg * ds.history_steps + countStaticChannels(ds) + countForcingChannels(ds);
  return `"""Generated offline by AtmosToy Studio (MIT License) — connect backend for full DAG export.

Model: ${ir.name}
Variables: ${ds.variables.join(', ')} (history_steps=${ds.history_steps})
Canonical layout: Channel-Last ([B, 32, 64, D] / [B, N, D])
"""

import torch
import torch.nn as nn


class AtmosToyModel(nn.Module):
    def __init__(self, in_channels: int = ${cTotal}, out_vars: int = ${cProg}) -> None:
        super().__init__()
        self.proj_in = nn.Linear(in_channels, 128)
        self.norm = nn.LayerNorm(128)
        self.mlp = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))
        self.head = nn.Linear(128, out_vars)

    def forward(self, x: torch.Tensor, prog_last: torch.Tensor | None = None) -> torch.Tensor:
        h = self.proj_in(x)
        h = h + self.mlp(self.norm(h))
        delta = self.head(h)
        base = prog_last if prog_last is not None else x[..., :delta.shape[-1]]
        return base + delta
`;
}
