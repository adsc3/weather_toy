import { memo } from 'react';
import { Handle, Position, type NodeProps } from '@xyflow/react';
import { formatParamSummary, getOpDomains, NODE_CATALOG, type DomainKind } from '../engine/nodeCatalog';
import type { GradHealth, SpatialDomain } from '../types/modelIr';

export interface AtmosFlowNodeData extends Record<string, unknown> {
  nodeId: string;
  op: string;
  label: string;
  params: Record<string, string | number | boolean>;
  inDomain?: SpatialDomain;
  outShapeLabel?: string;
  outDomain?: SpatialDomain;
  paramCount?: number;
  gradNorm?: number;
  gradHealth?: GradHealth;
  isContainer?: boolean;
  onDrillDown?: (ref: string) => void;
}

function fmtShort(n?: number): string {
  if (!n) return '';
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`;
  return `${n}`;
}

function domainPortHint(dom: DomainKind): string {
  if (dom === 'Grid') return 'Grid [B, Lat, Lon, D] (2D 格子)';
  if (dom === 'Tokens') return 'Tokens [B, N, D] (1D トークン列)';
  if (dom === 'Mesh') return 'Mesh [B, V, D] (球面正二十面体メッシュ)';
  if (dom === 'Spectral') return 'Spectral [B, Lat, Lon, D]';
  return 'Any (Grid / Tokens / Mesh 共通)';
}

export const FlowNode = memo(function FlowNode({ data, selected }: NodeProps) {
  const d = data as AtmosFlowNodeData;
  const meta = NODE_CATALOG[d.op];
  const inputs = meta?.inputs ?? [{ id: 'in' }];
  const outputs = meta?.outputs ?? [{ id: 'out' }];
  const { inDomain: opIn, outDomain: opOut } = getOpDomains(d.op);
  const acceptDoms = meta?.acceptDomains;
  const effectiveIn: DomainKind = acceptDoms
    ? d.inDomain && acceptDoms.includes(d.inDomain)
      ? d.inDomain
      : opIn
    : opIn !== 'Any'
      ? opIn
      : (d.inDomain ?? 'Any');
  const effectiveOut: DomainKind = acceptDoms
    ? d.outDomain && acceptDoms.includes(d.outDomain)
      ? d.outDomain
      : effectiveIn
    : opOut !== 'Any'
      ? opOut
      : (d.outDomain ?? d.inDomain ?? 'Any');
  const isTransition =
    inputs.length > 0 &&
    outputs.length > 0 &&
    effectiveIn !== effectiveOut &&
    effectiveIn !== 'Any' &&
    effectiveOut !== 'Any';
  const badgeDomain: DomainKind =
    outputs.length > 0 ? effectiveOut : effectiveIn;
  const paramSummary = formatParamSummary(d.op, d.params);
  const statusClass = d.gradHealth === 'error' ? 'is-error' : d.gradHealth === 'warn' ? 'is-warn' : '';
  const containerClass = d.isContainer ? 'is-container' : '';

  const multiInClass = inputs.length > 1 ? 'has-multi-in' : '';
  const multiOutClass = outputs.length > 1 ? 'has-multi-out' : '';

  const ref = typeof d.params.ref === 'string' ? d.params.ref : '';

  return (
    <div
      className={`at-node ${selected ? 'selected' : ''} ${statusClass} ${containerClass} ${multiInClass} ${multiOutClass}`}
      onDoubleClick={() => {
        if (d.isContainer && ref && d.onDrillDown) {
          d.onDrillDown(ref);
        }
      }}
    >
      {/* Input handles */}
      {inputs.map((h, i) => {
        const pct = ((i + 1) / (inputs.length + 1)) * 100;
        return (
          <div key={`in-${h.id}`}>
            <Handle
              type="target"
              position={Position.Left}
              id={h.id}
              className={`handle-${effectiveIn}`}
              title={`入力 (${h.label ?? h.id}): ${domainPortHint(effectiveIn)}`}
              style={{ top: `${pct}%` }}
            />
            {inputs.length > 1 && h.label && (
              <span
                className="at-handle-label"
                style={{ left: 7, top: `calc(${pct}% - 7px)` }}
              >
                {h.label}
              </span>
            )}
          </div>
        );
      })}

      {/* Output handles */}
      {outputs.map((h, i) => {
        const pct = ((i + 1) / (outputs.length + 1)) * 100;
        return (
          <div key={`out-${h.id}`}>
            <Handle
              type="source"
              position={Position.Right}
              id={h.id}
              className={`handle-${effectiveOut}`}
              title={`出力 (${h.label ?? h.id}): ${domainPortHint(effectiveOut)}`}
              style={{ top: `${pct}%` }}
            />
            {outputs.length > 1 && h.label && (
              <span
                className="at-handle-label"
                style={{ right: 7, top: `calc(${pct}% - 7px)` }}
              >
                {h.label}
              </span>
            )}
          </div>
        );
      })}

      <div className="at-node-head">
        <span className="at-node-title" title={d.label}>{d.label}</span>
        {isTransition ? (
          <span
            className="domain-transition"
            title={`空間型を変換: ${effectiveIn} → ${effectiveOut}`}
          >
            <span className={`domain-glyph domain-glyph-${effectiveIn}`} />
            <span style={{ color: `var(--dom-${effectiveIn.toLowerCase()})` }}>
              {effectiveIn === 'Tokens' ? 'Tok' : effectiveIn}
            </span>
            <span style={{ color: 'var(--ink-muted)' }}>→</span>
            <span className={`domain-glyph domain-glyph-${effectiveOut}`} />
            <span style={{ color: `var(--dom-${effectiveOut.toLowerCase()})` }}>
              {effectiveOut === 'Tokens' ? 'Tok' : effectiveOut}
            </span>
          </span>
        ) : (
          <span className={`domain-chip domain-${badgeDomain}`} title={domainPortHint(badgeDomain)}>
            <span className={`domain-glyph domain-glyph-${badgeDomain}`} />
            {badgeDomain}
          </span>
        )}
      </div>

      <div className="at-node-body">
        <div className="at-node-op">{d.op}</div>
        {paramSummary && <div className="at-node-params">{paramSummary}</div>}
        {d.gradHealth === 'warn' && d.gradNorm !== undefined && (
          <div style={{ fontSize: 10, color: 'var(--warn)', fontFamily: 'var(--font-mono)' }}>
            grad≈{d.gradNorm.toFixed(2)}（不安定気味）
          </div>
        )}
      </div>

      <div className="at-node-foot">
        <span title="推定出力テンソル形状">{d.outShapeLabel ?? '—'}</span>
        {d.isContainer ? (
          <span className="at-drill-hint">Wクリックで展開 →</span>
        ) : d.paramCount ? (
          <span style={{ color: 'var(--ink-muted)' }}>{fmtShort(d.paramCount)}p</span>
        ) : null}
      </div>
    </div>
  );
});
