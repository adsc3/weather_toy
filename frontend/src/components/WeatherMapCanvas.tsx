import { useEffect, useRef, useState } from 'react';
import { LAT, LON, WORLD_COASTLINES } from '../engine/weatherSim';

export type MapPalette = 'geopotential' | 'thermal' | 'diverging' | 'wind';

interface WeatherMapCanvasProps {
  field: Float32Array;
  latSize?: number;
  lonSize?: number;
  title: string;
  subtitle?: string;
  unit: string;
  palette: MapPalette;
  vmin: number;
  vmax: number;
  contourStep?: number;
  interactivePaint?: boolean;
  onPaint?: (latDeg: number, lonDeg: number) => void;
  markers?: Array<{ latDeg: number; lonDeg: number; ampMeters: number }>;
  badge?: string;
}

function resolveGridDims(fieldLen: number, latSize?: number, lonSize?: number): [number, number] {
  if (latSize && lonSize && latSize * lonSize === fieldLen) {
    return [latSize, lonSize];
  }
  if (fieldLen === 121 * 240) return [121, 240];
  if (fieldLen === 64 * 128) return [64, 128];
  if (fieldLen === 32 * 64) return [32, 64];
  if (latSize && lonSize && latSize > 0 && lonSize > 0) return [latSize, lonSize];
  return [LAT, LON];
}

type RGB = [number, number, number];

function lerpRGB(c1: RGB, c2: RGB, t: number): RGB {
  return [
    Math.round(c1[0] + (c2[0] - c1[0]) * t),
    Math.round(c1[1] + (c2[1] - c1[1]) * t),
    Math.round(c1[2] + (c2[2] - c1[2]) * t),
  ];
}

function sampleStops(stops: RGB[], t: number): RGB {
  const x = Math.max(0, Math.min(1, t));
  const scaled = x * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  return lerpRGB(stops[idx], stops[idx + 1], scaled - idx);
}

const PALETTES: Record<MapPalette, RGB[]> = {
  // Crisp meteorological drafting palette (deep marine -> slate teal -> warm sand -> rust ochre)
  geopotential: [
    [22, 54, 98],
    [35, 108, 168],
    [82, 168, 190],
    [195, 224, 214],
    [245, 228, 168],
    [227, 154, 82],
    [172, 62, 48],
  ],
  thermal: [
    [30, 58, 128],
    [52, 130, 196],
    [146, 206, 218],
    [242, 238, 194],
    [238, 168, 86],
    [192, 58, 42],
  ],
  diverging: [
    [24, 82, 158],
    [116, 168, 218],
    [248, 250, 252],
    [236, 146, 112],
    [176, 40, 36],
  ],
  wind: [
    [244, 248, 252],
    [182, 214, 232],
    [76, 148, 186],
    [22, 92, 140],
    [18, 42, 82],
  ],
};

function cssGradient(palette: MapPalette): string {
  const stops = PALETTES[palette]
    .map((rgb, i, arr) => `rgb(${rgb[0]},${rgb[1]},${rgb[2]}) ${Math.round((i / (arr.length - 1)) * 100)}%`)
    .join(', ');
  return `linear-gradient(90deg, ${stops})`;
}

/** Sample global grid with periodic longitude bilinear interpolation. */
function sampleBilinear(
  field: Float32Array,
  latIdx: number,
  lonIdx: number,
  gridLat: number,
  gridLon: number
): number {
  const i0 = Math.max(0, Math.min(gridLat - 1, Math.floor(latIdx)));
  const i1 = Math.min(gridLat - 1, i0 + 1);
  const fi = Math.max(0, Math.min(1, latIdx - i0));

  const lw = ((lonIdx % gridLon) + gridLon) % gridLon;
  const j0 = Math.floor(lw) % gridLon;
  const j1 = (j0 + 1) % gridLon;
  const fj = lw - Math.floor(lw);

  const v00 = field[i0 * gridLon + j0] ?? 0;
  const v01 = field[i0 * gridLon + j1] ?? 0;
  const v10 = field[i1 * gridLon + j0] ?? 0;
  const v11 = field[i1 * gridLon + j1] ?? 0;
  return (v00 * (1 - fj) + v01 * fj) * (1 - fi) + (v10 * (1 - fj) + v11 * fj) * fi;
}

/** Marching-squares contour segments on an arbitrary global field. */
function drawContours(
  ctx: CanvasRenderingContext2D,
  field: Float32Array,
  gridLat: number,
  gridLon: number,
  w: number,
  h: number,
  vmin: number,
  vmax: number,
  step: number
) {
  const cellW = w / gridLon;
  const cellH = h / Math.max(1, gridLat - 1);
  ctx.save();
  ctx.lineWidth = gridLon >= 128 ? 0.65 : 0.75;
  ctx.strokeStyle = 'rgba(15, 34, 51, 0.34)';

  const startLevel = Math.ceil(vmin / step) * step;
  for (let level = startLevel; level <= vmax; level += step) {
    ctx.beginPath();
    for (let i = 0; i < gridLat - 1; i++) {
      for (let j = 0; j < gridLon; j++) {
        const jNext = (j + 1) % gridLon;
        const v0 = field[i * gridLon + j] - level;
        const v1 = field[i * gridLon + jNext] - level;
        const v2 = field[(i + 1) * gridLon + jNext] - level;
        const v3 = field[(i + 1) * gridLon + j] - level;

        const pts: Array<[number, number]> = [];
        const x0 = j * cellW;
        const x1 = (j + 1) * cellW;
        const y0 = i * cellH;
        const y1 = (i + 1) * cellH;

        if ((v0 > 0) !== (v1 > 0)) pts.push([x0 + (v0 / (v0 - v1)) * (x1 - x0), y0]);
        if ((v1 > 0) !== (v2 > 0)) pts.push([x1, y0 + (v1 / (v1 - v2)) * (y1 - y0)]);
        if ((v2 > 0) !== (v3 > 0)) pts.push([x1 - (v2 / (v2 - v3)) * (x1 - x0), y1]);
        if ((v3 > 0) !== (v0 > 0)) pts.push([x0, y1 - (v3 / (v3 - v0)) * (y1 - y0)]);

        if (pts.length >= 2) {
          ctx.moveTo(pts[0][0], pts[0][1]);
          ctx.lineTo(pts[1][0], pts[1][1]);
        }
        if (pts.length === 4) {
          ctx.moveTo(pts[2][0], pts[2][1]);
          ctx.lineTo(pts[3][0], pts[3][1]);
        }
      }
    }
    ctx.stroke();
  }
  ctx.restore();
}

export function WeatherMapCanvas({
  field,
  latSize,
  lonSize,
  title,
  subtitle,
  unit,
  palette,
  vmin,
  vmax,
  contourStep,
  interactivePaint = false,
  onPaint,
  markers,
  badge,
}: WeatherMapCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverInfo, setHoverInfo] = useState<{ lat: number; lon: number; val: number } | null>(null);

  const [gridLat, gridLon] = resolveGridDims(field.length, latSize, lonSize);
  const width = gridLon >= 128 ? 480 : 384;
  const height = gridLon >= 128 ? 240 : 192;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(width, height);
    const data = img.data;
    const stops = PALETTES[palette];
    const span = Math.max(1e-6, vmax - vmin);

    for (let y = 0; y < height; y++) {
      const latIdx = (y / (height - 1)) * (gridLat - 1);
      for (let x = 0; x < width; x++) {
        const lonIdx = (x / width) * gridLon;
        const val = sampleBilinear(field, latIdx, lonIdx, gridLat, gridLon);
        const norm = (val - vmin) / span;
        const [r, g, b] = sampleStops(stops, norm);
        const p = (y * width + x) * 4;
        data[p] = r;
        data[p + 1] = g;
        data[p + 2] = b;
        data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    // Optional contour lines
    if (contourStep && contourStep > 0) {
      drawContours(ctx, field, gridLat, gridLon, width, height, vmin, vmax, contourStep);
    }

    // Subtle equirectangular graticule ticks
    ctx.save();
    ctx.strokeStyle = 'rgba(15, 34, 51, 0.14)';
    ctx.lineWidth = 0.6;
    ctx.setLineDash([3, 4]);
    for (const lat of [-60, -30, 0, 30, 60]) {
      const y = ((90 - lat) / 180) * height;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }
    for (const lon of [60, 120, 180, 240, 300]) {
      const x = (lon / 360) * width;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }
    ctx.restore();

    // World coastlines (0..360 deg lon)
    ctx.save();
    ctx.strokeStyle = 'rgba(15, 34, 51, 0.72)';
    ctx.lineWidth = 1.05;
    ctx.lineJoin = 'round';
    for (const ring of WORLD_COASTLINES) {
      ctx.beginPath();
      let prevLon = ring[0][0];
      ring.forEach(([lon, lat], idx) => {
        const x = (lon / 360) * width;
        const y = ((90 - lat) / 180) * height;
        if (idx === 0 || Math.abs(lon - prevLon) > 180) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
        prevLon = lon;
      });
      ctx.stroke();
    }
    ctx.restore();

    // User-painted butterfly perturbation markers
    if (markers && markers.length > 0) {
      for (const m of markers) {
        const x = (m.lonDeg / 360) * width;
        const y = ((90 - m.latDeg) / 180) * height;
        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = m.ampMeters >= 0 ? 'rgba(180, 105, 14, 0.9)' : 'rgba(21, 101, 168, 0.9)';
        ctx.fill();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();
      }
    }
  }, [field, gridLat, gridLon, width, height, palette, vmin, vmax, contourStep, markers]);

  const getCoords = (ev: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = ev.currentTarget.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
    const ry = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
    const lonDeg = rx * 360;
    const latDeg = 90 - ry * 180;
    const val = sampleBilinear(field, ry * (gridLat - 1), rx * gridLon, gridLat, gridLon);
    return { latDeg, lonDeg, val };
  };

  return (
    <div className="map-card">
      <div className="map-card-head">
        <span>{title}</span>
        {badge ? (
          <span className="domain-chip domain-Grid">{badge}</span>
        ) : (
          subtitle && <span style={{ fontSize: 10.5, fontWeight: 400, color: 'var(--ink-muted)' }}>{subtitle}</span>
        )}
      </div>
      <div className="map-wrap">
        <canvas
          ref={canvasRef}
          width={width}
          height={height}
          className="map-canvas"
          style={interactivePaint ? { cursor: 'cell' } : undefined}
          onMouseMove={(e) => {
            const c = getCoords(e);
            setHoverInfo({ lat: c.latDeg, lon: c.lonDeg, val: c.val });
          }}
          onMouseLeave={() => setHoverInfo(null)}
          onClick={(e) => {
            if (interactivePaint && onPaint) {
              const c = getCoords(e);
              onPaint(c.latDeg, c.lonDeg);
            }
          }}
        />
        {hoverInfo && (() => {
          const span = Math.abs(vmax - vmin);
          const dec = span < 0.05 ? 4 : span < 2 ? 3 : span < 20 ? 2 : 1;
          return (
            <div className="map-tooltip">
              {hoverInfo.lat.toFixed(0)}°N {hoverInfo.lon.toFixed(0)}°E · {hoverInfo.val.toFixed(dec)} {unit}
            </div>
          );
        })()}
      </div>
      {(() => {
        const span = Math.abs(vmax - vmin);
        const dec = span < 0.05 ? 4 : span < 2 ? 3 : span < 20 ? 1 : 0;
        return (
          <div className="colorbar-row">
            <span>{vmin.toFixed(dec)}</span>
            <div className="colorbar-bar" style={{ background: cssGradient(palette) }} />
            <span>
              {vmax.toFixed(dec)} {unit}
            </span>
          </div>
        );
      })()}
    </div>
  );
}
