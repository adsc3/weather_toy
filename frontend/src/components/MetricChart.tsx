interface Series {
  name: string;
  color: string;
  values: number[];
  dashed?: boolean;
  width?: number;
}

interface LineChartProps {
  xValues: number[];
  series: Series[];
  xLabel: string;
  yLabel: string;
  yMin?: number;
  yMax?: number;
  logX?: boolean;
  logY?: boolean;
  thresholdY?: { value: number; label: string; color?: string };
  vMarkers?: Array<{ x: number; label: string; color?: string }>;
  height?: number;
}

function formatYTick(v: number, span: number, logY: boolean): string {
  if (logY) {
    if (v <= 0) return '0';
    const exp = Math.log10(v);
    if (Math.abs(exp - Math.round(exp)) < 0.05) {
      const e = Math.round(exp);
      if (e >= -2 && e <= 2) return Number(v.toPrecision(2)).toString();
      return `1e${e}`;
    }
    return v < 0.01 || v >= 1e4 ? v.toExponential(1) : Number(v.toPrecision(2)).toString();
  }
  if (Math.abs(v) < 1e-12) return '0';
  const ref = Math.max(Math.abs(v), span);
  if (ref >= 100) return v.toFixed(0);
  if (ref >= 10) return v.toFixed(1);
  if (ref >= 0.5) return v.toFixed(2);
  if (ref >= 0.05) return v.toFixed(3);
  if (ref >= 0.005) return v.toFixed(4);
  return v.toExponential(1);
}

export function LineChart({
  xValues,
  series,
  xLabel,
  yLabel,
  yMin,
  yMax,
  logX = false,
  logY = false,
  thresholdY,
  vMarkers,
  height = 190,
}: LineChartProps) {
  const w = 520;
  const h = height;
  const padL = 56;
  const padR = 16;
  const padT = vMarkers && vMarkers.length > 0 ? 22 : 14;
  const padB = 30;
  const iw = w - padL - padR;
  const ih = h - padT - padB;

  const allY = series.flatMap((s) => s.values).filter((v) => Number.isFinite(v));
  const posY = allY.filter((v) => v > 0);
  const hasData = allY.length > 0;

  let safeMinY: number;
  let safeMaxY: number;

  if (logY) {
    const minPos = posY.length > 0 ? Math.min(...posY) : 1e-3;
    const maxPos = posY.length > 0 ? Math.max(...posY) : 1;
    const lo = yMin !== undefined && yMin > 0 ? yMin : minPos * 0.8;
    const hi = yMax !== undefined && yMax > 0 ? yMax : maxPos * 1.25;
    safeMinY = Math.max(1e-7, lo);
    safeMaxY = Math.max(safeMinY * 2, hi);
  } else if (!hasData) {
    safeMinY = yMin ?? 0;
    safeMaxY = yMax ?? 1;
  } else {
    let dataMin = Math.min(...allY);
    let dataMax = Math.max(...allY);
    if (thresholdY && Number.isFinite(thresholdY.value)) {
      if (yMin === undefined) dataMin = Math.min(dataMin, thresholdY.value);
      if (yMax === undefined) dataMax = Math.max(dataMax, thresholdY.value);
    }
    const span = dataMax - dataMin;
    const pad = span > 1e-12 ? span * 0.1 : Math.max(Math.abs(dataMax) * 0.15, 1e-4);
    safeMinY = yMin !== undefined ? yMin : dataMin - pad;
    safeMaxY = yMax !== undefined ? yMax : dataMax + pad;
    if (safeMaxY <= safeMinY + 1e-12) {
      safeMaxY = safeMinY + Math.max(Math.abs(safeMinY) * 0.2, 1e-4);
    }
  }

  const ySpan = safeMaxY - safeMinY;
  const rawMinX = xValues.length > 0 ? Math.min(...xValues) : 0;
  const rawMaxX = xValues.length > 0 ? Math.max(...xValues) : 1;

  const tx = (x: number) => {
    if (rawMaxX <= rawMinX) return padL + iw * 0.5;
    if (logX) {
      const a = Math.log10(Math.max(1, rawMinX));
      const b = Math.log10(Math.max(2, rawMaxX));
      return padL + ((Math.log10(Math.max(1, x)) - a) / Math.max(1e-6, b - a)) * iw;
    }
    return padL + ((x - rawMinX) / Math.max(1e-6, rawMaxX - rawMinX)) * iw;
  };

  const ty = (y: number) => {
    if (logY) {
      const a = Math.log10(safeMinY);
      const b = Math.log10(safeMaxY);
      const v = Math.log10(Math.max(safeMinY, y));
      return padT + ih - ((v - a) / Math.max(1e-6, b - a)) * ih;
    }
    return padT + ih - ((y - safeMinY) / Math.max(1e-12, ySpan)) * ih;
  };

  let yTicks: number[];
  if (logY) {
    const eMin = Math.floor(Math.log10(safeMinY));
    const eMax = Math.ceil(Math.log10(safeMaxY));
    const decadeStep = Math.max(1, Math.ceil((eMax - eMin) / 6));
    const decades: number[] = [];
    for (let e = eMin; e <= eMax; e += decadeStep) {
      const val = Math.pow(10, e);
      if (val >= safeMinY * 0.99 && val <= safeMaxY * 1.01) decades.push(val);
    }
    if (decades.length >= 2) {
      yTicks = decades;
    } else {
      const a = Math.log10(safeMinY);
      const b = Math.log10(safeMaxY);
      yTicks = Array.from({ length: 5 }, (_, i) => Math.pow(10, a + ((b - a) * i) / 4));
    }
  } else {
    yTicks = Array.from({ length: 5 }, (_, i) => safeMinY + (ySpan * i) / 4);
  }

  const xTickIdx =
    xValues.length <= 6
      ? xValues.map((_, i) => i)
      : [0, Math.floor((xValues.length - 1) * 0.25), Math.floor((xValues.length - 1) * 0.5), Math.floor((xValues.length - 1) * 0.75), xValues.length - 1];

  return (
    <div style={{ width: '100%' }}>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {/* Horizontal gridlines & Y ticks */}
        {yTicks.map((tv, idx) => {
          const y = ty(tv);
          const lbl = formatYTick(tv, ySpan, logY);
          return (
            <g key={`${idx}-${tv}`}>
              <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="#e6ecf2" strokeWidth={1} />
              <text x={padL - 6} y={y + 3} textAnchor="end" fontSize={9.5} fill="#6b7d8e" fontFamily="JetBrains Mono, monospace">
                {lbl}
              </text>
            </g>
          );
        })}

        {/* Vertical stage transition markers (e.g. rollout step changes) */}
        {vMarkers &&
          vMarkers.map((mk, idx) => {
            if (mk.x < rawMinX || mk.x > rawMaxX) return null;
            const x = tx(mk.x);
            const col = mk.color ?? '#7c3aed';
            const anchor = x > w - padR - 44 ? 'end' : x < padL + 36 ? 'start' : 'middle';
            return (
              <g key={`vm-${idx}-${mk.x}`}>
                <line
                  x1={x}
                  x2={x}
                  y1={padT}
                  y2={padT + ih}
                  stroke={col}
                  strokeWidth={1.15}
                  strokeDasharray="3 3"
                  opacity={0.75}
                />
                <text
                  x={x}
                  y={padT - 5}
                  textAnchor={anchor}
                  fontSize={8.8}
                  fontWeight={700}
                  fill={col}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {mk.label}
                </text>
              </g>
            );
          })}

        {/* X axis ticks */}
        {xTickIdx.map((idx) => {
          const xv = xValues[idx];
          if (xv === undefined) return null;
          const x = tx(xv);
          return (
            <text
              key={`${idx}-${xv}`}
              x={x}
              y={h - 11}
              textAnchor="middle"
              fontSize={9.5}
              fill="#6b7d8e"
              fontFamily="JetBrains Mono, monospace"
            >
              {xv}
            </text>
          );
        })}

        {/* Axes labels */}
        <text x={padL + iw / 2} y={h - 1} textAnchor="middle" fontSize={9.5} fill="#435769">
          {xLabel}
        </text>
        <text x={11} y={padT + ih / 2} textAnchor="middle" fontSize={9.5} fill="#435769" transform={`rotate(-90 11 ${padT + ih / 2})`}>
          {yLabel}
        </text>

        {/* Optional threshold line (e.g. ACC = 0.6) */}
        {thresholdY && (
          <g>
            <line
              x1={padL}
              x2={w - padR}
              y1={ty(thresholdY.value)}
              y2={ty(thresholdY.value)}
              stroke={thresholdY.color ?? '#0e7c7b'}
              strokeWidth={Math.abs(thresholdY.value) < 1e-12 ? 1.25 : 1}
              strokeDasharray="4 4"
            />
            <text
              x={w - padR - 4}
              y={ty(thresholdY.value) - 4}
              textAnchor="end"
              fontSize={9}
              fill={thresholdY.color ?? '#0e7c7b'}
              fontFamily="JetBrains Mono, monospace"
            >
              {thresholdY.label}
            </text>
          </g>
        )}

        {/* Frame */}
        <line x1={padL} x2={padL} y1={padT} y2={padT + ih} stroke="#c2cdd8" strokeWidth={1} />
        <line x1={padL} x2={w - padR} y1={padT + ih} y2={padT + ih} stroke="#c2cdd8" strokeWidth={1} />

        {/* Data lines & markers for short series */}
        {series.map((s) => {
          const pts = s.values
            .map((v, i) => ({ x: tx(xValues[i] ?? i), y: ty(v), v }))
            .filter((p) => Number.isFinite(p.v));
          if (pts.length === 0) return null;
          const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
          return (
            <g key={s.name}>
              {pts.length >= 2 && (
                <path
                  d={d}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={s.width ?? 2}
                  strokeDasharray={s.dashed ? '5 4' : undefined}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              )}
              {pts.length <= 12 &&
                pts.map((p, i) => (
                  <circle key={i} cx={p.x} cy={p.y} r={2.6} fill={s.color} />
                ))}
            </g>
          );
        })}
      </svg>

      {/* Legend */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, padding: '2px 8px 4px 56px', fontSize: 10.5, color: 'var(--ink-secondary)' }}>
        {series.map((s) => (
          <span key={s.name} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
            <span
              style={{
                width: 14,
                height: 0,
                borderTop: `2px ${s.dashed ? 'dashed' : 'solid'} ${s.color}`,
                display: 'inline-block',
              }}
            />
            {s.name}
          </span>
        ))}
      </div>
    </div>
  );
}
