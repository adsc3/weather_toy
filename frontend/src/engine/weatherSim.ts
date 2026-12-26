/**
 * Realistic global 64x32 (5.625 deg) atmospheric field generator,
 * simplified world coastlines (0..360 deg lon, -90..90 deg lat),
 * forecast degradation simulator, and barotropic Rossby butterfly-effect propagator.
 */

export const LAT = 32;
export const LON = 64;

export interface Perturbation {
  latDeg: number;
  lonDeg: number;
  ampMeters: number; // e.g., +160 (High) or -160 (Low)
}

export interface ForecastStyle {
  epochProgress: number; // 0..1
  blurFactor: number;    // 0.35..1.15
  seamPenalty: number;   // 0..0.9
  skillFactor: number;   // 0.58..1.65
}

/** Latitude center of row i (0 = North, lat-1 = South). */
export function rowToLat(i: number, lat = LAT): number {
  if (lat === 121) return 90.0 - (i / (lat - 1)) * 180.0;
  const half = 90.0 / lat;
  return 90.0 - half - (i / Math.max(1, lat - 1)) * (180.0 - 2 * half);
}

/** Longitude center of col j (0 = 0°, lon-1 = 360*(lon-1)/lon). */
export function colToLon(j: number, lon = LON): number {
  return (j / lon) * 360.0;
}

function wrapLonDist(lon1: number, lon2: number): number {
  const d = ((lon1 - lon2 + 540) % 360) - 180;
  return d;
}

/** Generate physically plausible ground-truth global field evolving over leadHours. */
export function generateTruthField(
  variable: string,
  leadHours: number,
  caseSeed = 0,
  latSize = LAT,
  lonSize = LON
): Float32Array {
  const field = new Float32Array(latSize * lonSize);
  const tDays = leadHours / 24.0;
  const phase0 = caseSeed * 1.15;

  for (let i = 0; i < latSize; i++) {
    const lat = rowToLat(i, latSize);
    const phi = (lat * Math.PI) / 180;
    const sinPhi = Math.sin(phi);
    const cosPhi = Math.cos(phi);
    // Mid-latitude wave envelope peaking near 42-52 deg N/S
    const envNH = Math.exp(-Math.pow((lat - 46) / 21, 2));
    const envSH = Math.exp(-Math.pow((lat + 48) / 19, 2));
    const waveEnv = 0.95 * envNH + 0.72 * envSH;

    for (let j = 0; j < lonSize; j++) {
      const lon = colToLon(j, lonSize);
      const lam = (lon * Math.PI) / 180;

      // Rossby wave packet (wavenumbers 3, 4, 5, 6) propagating eastward
      const w3 = Math.sin(3 * lam - 0.32 * tDays + 0.8 + phase0);
      const w4 = Math.sin(4 * lam - 0.68 * tDays - 1.1 + phase0 * 0.7);
      const w5 = Math.sin(5 * lam - 0.95 * tDays + 2.2 - phase0 * 0.5);
      const w6 = Math.cos(6 * lam - 1.18 * tDays + 0.4 + phase0 * 0.9);
      const waves = (115 * w3 + 98 * w4 + 62 * w5 + 34 * w6) * waveEnv;

      // Developing East Asia / Pacific trough dipole for recognizable winter weather maps
      const stormLon = (142 + tDays * 14.5 + caseSeed * 18) % 360;
      const dStorm = wrapLonDist(lon, stormLon);
      const storm = -155 * (1 + 0.14 * Math.min(tDays, 4)) * Math.exp(-(dStorm * dStorm) / 480 - Math.pow((lat - 41) / 13, 2));

      // Blocking high near North Atlantic / Europe
      const blkLon = (348 + tDays * 5.2 + caseSeed * 12) % 360;
      const dBlk = wrapLonDist(lon, blkLon);
      const block = 132 * Math.exp(-(dBlk * dBlk) / 620 - Math.pow((lat - 54) / 14, 2));

      // Subtropical ridge
      const subtrop = 45 * Math.cos(2 * lam - 0.1 * tDays) * Math.exp(-Math.pow((lat - 22) / 14, 2));

      const z500 = 5510 + 365 * Math.cos(phi) - 245 * sinPhi * sinPhi + (lat > 0 ? -45 * sinPhi : 25 * sinPhi) + waves + storm + block + subtrop;

      const vUpper = variable.toUpperCase();
      if (variable === 'Z500') {
        field[i * lonSize + j] = z500;
      } else if (/^Z\d+$/.test(vUpper)) {
        const lvl = Number(vUpper.slice(1));
        const baseZ = 44330 * (1 - Math.pow(lvl / 1013.25, 0.1903));
        const ampScale = Math.min(2.2, Math.max(0.4, 500 / Math.max(lvl, 80)));
        field[i * lonSize + j] = baseZ + (z500 - 5510) * ampScale;
      } else if (variable === 'T850' || /^T\d+$/.test(vUpper) || vUpper === 'T2M' || vUpper === 'SST') {
        const lvl = /^T\d+$/.test(vUpper) ? Number(vUpper.slice(1)) : vUpper === 'T2M' || vUpper === 'SST' ? 1000 : 850;
        const baseT = vUpper === 'SST' ? 275 + 26 * Math.pow(cosPhi, 1.3) : 270.5 + (lvl - 850) * 0.08 + 24.5 * Math.pow(cosPhi, 1.4) - 11.5 * Math.abs(sinPhi);
        const thermalWave = (9.5 * w4 + 5.8 * Math.sin(3 * lam - 0.25 * tDays + 1.3)) * waveEnv;
        const tStorm = -7.5 * Math.exp(-Math.pow(wrapLonDist(lon, stormLon - 8), 2) / 520 - Math.pow((lat - 43) / 13, 2));
        field[i * lonSize + j] = vUpper === 'SST' ? Math.max(271.2, baseT + 0.22 * thermalWave) : baseT + thermalWave + tStorm;
      } else if (vUpper === 'TISR') {
        const subsolarLon = (180 - (tDays % 1) * 360 + 360) % 360;
        const dSun = wrapLonDist(lon, subsolarLon) * (Math.PI / 180);
        const cosZen = Math.max(0, cosPhi * Math.cos(dSun));
        field[i * lonSize + j] = 28 * Math.pow(cosZen, 1.15);
      } else if (variable === 'U500' || /^U\d+$/.test(vUpper) || vUpper === 'U10') {
        const lvl = /^U\d+$/.test(vUpper) ? Number(vUpper.slice(1)) : vUpper === 'U10' ? 1000 : 500;
        const jetScale = vUpper === 'U10' ? 0.22 : Math.min(1.65, Math.max(0.45, Math.sqrt(500 / Math.max(lvl, 100))));
        const jet = (34 * envNH + 38 * envSH) * jetScale;
        const uPert = (9.5 * Math.cos(4 * lam - 0.68 * tDays - 1.1) + 5.5 * w3) * waveEnv * jetScale;
        field[i * lonSize + j] = -4.5 * Math.exp(-Math.pow(lat / 16, 2)) + jet + uPert;
      } else if (/^WS\d+$/.test(vUpper) || vUpper === 'WS10') {
        const wsScale = vUpper === 'WS10' ? 0.35 : 1.0;
        const jet = (30 * envNH + 34 * envSH) * wsScale;
        const pert = (8.5 * Math.abs(Math.cos(4 * lam - 0.68 * tDays - 1.1)) + 4.5 * Math.abs(w3)) * waveEnv * wsScale;
        field[i * lonSize + j] = 3.2 * wsScale + jet + pert;
      } else if (variable === 'V500' || /^V\d+$/.test(vUpper) || vUpper === 'V10') {
        const vScale = vUpper === 'V10' ? 0.3 : 1.0;
        const vPert = (18.5 * Math.cos(4 * lam - 0.68 * tDays - 1.1) + 12 * Math.cos(5 * lam - 0.95 * tDays + 2.2) + 8 * w3) * waveEnv;
        const vStorm = 12 * Math.sin((dStorm / 22)) * Math.exp(-(dStorm * dStorm) / 520 - Math.pow((lat - 41) / 12, 2));
        field[i * lonSize + j] = (vPert + vStorm) * vScale;
      } else if (/^Q\d+$/.test(vUpper) || vUpper === 'TCWV') {
        const lvl = /^Q\d+$/.test(vUpper) ? Number(vUpper.slice(1)) : 850;
        const qBase = vUpper === 'TCWV' ? 48 * Math.pow(cosPhi, 2.2) : 14 * Math.pow(lvl / 850, 1.8) * Math.pow(cosPhi, 2.2);
        const arPlume = (vUpper === 'TCWV' ? 18 : 4.5) * Math.exp(-Math.pow(wrapLonDist(lon, stormLon + 14), 2) / 480 - Math.pow((lat - 28) / 12, 2));
        field[i * lonSize + j] = Math.max(0.05, qBase + arPlume * (0.6 + 0.4 * Math.sin(3 * lam - 0.3 * tDays)));
      } else if (vUpper === 'TP6H') {
        const itcz = 5.5 * Math.exp(-Math.pow(lat / 7, 2)) * (0.55 + 0.45 * Math.sin(5 * lam - 0.8 * tDays));
        const front = 9.0 * Math.exp(-Math.pow(wrapLonDist(lon, stormLon + 6), 2) / 260 - Math.pow((lat - 39) / 9, 2));
        field[i * lonSize + j] = Math.max(0, itcz + front - 1.2);
      } else if (vUpper === 'TCC') {
        const rawC = 0.42 + 0.28 * Math.sin(4 * lam - 0.55 * tDays) * waveEnv + 0.35 * Math.exp(-(dStorm * dStorm) / 420 - Math.pow((lat - 40) / 11, 2));
        field[i * lonSize + j] = Math.max(0, Math.min(1, rawC));
      } else if (/^W\d+$/.test(vUpper)) {
        const ascent = -0.35 * Math.exp(-Math.pow(wrapLonDist(lon, stormLon + 8), 2) / 360 - Math.pow((lat - 39) / 10, 2));
        const waveW = 0.14 * Math.sin(4 * lam - 0.68 * tDays) * waveEnv;
        field[i * lonSize + j] = ascent + waveW;
      } else if (vUpper === 'MSLP' || vUpper === 'SP') {
        // MSLP / SP (hPa)
        const sfcLow = -22 * Math.exp(-Math.pow(wrapLonDist(lon, (stormLon + 7) % 360), 2) / 360 - Math.pow((lat - 40) / 11, 2));
        const sfcHigh = 14 * Math.exp(-Math.pow(wrapLonDist(lon, (blkLon + 6) % 360), 2) / 540 - Math.pow((lat - 50) / 13, 2));
        const mslpWave = (8.5 * w3 + 6.2 * w4) * waveEnv;
        const elevDrop = vUpper === 'SP' ? -80 * Math.exp(-Math.pow(wrapLonDist(lon, 88), 2) / 520 - Math.pow((lat - 33) / 9, 2)) : 0;
        field[i * lonSize + j] = 1013.2 + 5.0 * Math.exp(-Math.pow((Math.abs(lat) - 31) / 11, 2)) - 6.5 * Math.exp(-Math.pow((Math.abs(lat) - 62) / 12, 2)) + mslpWave + sfcLow + sfcHigh + elevDrop;
      } else {
        field[i * lonSize + j] = (w3 * 0.6 + w4 * 0.4) * waveEnv + 0.3 * Math.cos(phi);
      }
    }
  }
  return field;
}

/** Deterministic pseudo-noise in [-1, 1] for early training epochs. */
function hashNoise(i: number, j: number, seed: number): number {
  const s = Math.sin(i * 12.9898 + j * 78.233 + seed * 37.719) * 43758.5453;
  return (s - Math.floor(s)) * 2 - 1;
}

/** Smooth a global field with periodic longitude wrap. */
function smoothField(src: Float32Array, passes: number, latSize = LAT, lonSize = LON): Float32Array {
  let cur = new Float32Array(src);
  for (let p = 0; p < passes; p++) {
    const next = new Float32Array(cur.length);
    for (let i = 0; i < latSize; i++) {
      const i0 = Math.max(0, i - 1);
      const i1 = Math.min(latSize - 1, i + 1);
      for (let j = 0; j < lonSize; j++) {
        const j0 = (j - 1 + lonSize) % lonSize;
        const j1 = (j + 1) % lonSize;
        next[i * lonSize + j] =
          (cur[i * lonSize + j] * 4 +
            cur[i * lonSize + j0] +
            cur[i * lonSize + j1] +
            cur[i0 * lonSize + j] +
            cur[i1 * lonSize + j]) /
          8;
      }
    }
    cur = next;
  }
  return cur;
}

/**
 * Generate model forecast field exhibiting realistic epoch learning,
 * Double Penalty blurring, phase drift, and 0/360° zero-padding seam artifacts.
 */
export function generateForecastField(
  variable: string,
  leadHours: number,
  style: ForecastStyle,
  caseSeed = 0,
  latSize = LAT,
  lonSize = LON
): Float32Array {
  const truth = generateTruthField(variable, leadHours, caseSeed, latSize, lonSize);
  const tDays = leadHours / 24.0;
  const conv = 1 - Math.exp(-3.4 * Math.max(0.03, style.epochProgress));
  const blurPasses = Math.round(style.blurFactor * tDays * 1.45);
  const smoothed = blurPasses > 0 ? smoothField(truth, blurPasses, latSize, lonSize) : new Float32Array(truth);

  const scale = variable === 'Z500' ? 1.0 : variable === 'T850' ? 0.045 : variable === 'MSLP' ? 0.095 : 0.08;
  const out = new Float32Array(latSize * lonSize);

  // Subtle eastward phase lag when skill is degraded
  const lagShiftCols = (style.skillFactor - 0.65) * tDays * 0.65 * (lonSize / LON);

  for (let i = 0; i < latSize; i++) {
    const lat = rowToLat(i, latSize);
    for (let j = 0; j < lonSize; j++) {
      // Sample shifted slightly westward to reflect imperfect advection speed
      const jf = (((j - lagShiftCols) % lonSize) + lonSize) % lonSize;
      const j0 = Math.floor(jf) % lonSize;
      const j1 = (j0 + 1) % lonSize;
      const frac = jf - Math.floor(jf);
      const val = smoothed[i * lonSize + j0] * (1 - frac) + smoothed[i * lonSize + j1] * frac;

      // Early epoch noise decaying smoothly
      const noise = hashNoise(i, j, caseSeed + leadHours) * 140 * scale * (1 - conv);

      // Longitude seam artifact at 0° / 360° if Zero Padding is used
      let seam = 0;
      if (style.seamPenalty > 0.05) {
        const edgeDist = Math.min(j, lonSize - 1 - j);
        const edgeBand = Math.round(4 * (lonSize / LON));
        if (edgeDist <= edgeBand) {
          const edgeFade = Math.exp(-(edgeDist / Math.max(1, lonSize / LON)) * 0.9);
          seam = Math.sin(lat * 0.35 + leadHours * 0.25) * 115 * scale * style.seamPenalty * edgeFade * Math.min(1.2, 0.3 + tDays * 0.35);
        }
      }

      // Residual bias drift proportional to skillFactor
      const bias =
        Math.sin((j / lonSize) * Math.PI * 6 + lat * 0.08 - tDays * 0.4) *
        28 *
        scale *
        Math.max(0, style.skillFactor - 0.55) *
        Math.sqrt(tDays);

      out[i * lonSize + j] = val + noise + seam + bias;
    }
  }
  return out;
}

/**
 * Compute butterfly-effect Rossby wave-train delta field from user-painted perturbations.
 * Group velocity > phase velocity produces realistic downstream dispersion across 0..120h.
 */
export function computePerturbationDelta(
  perturbations: Perturbation[],
  leadHours: number,
  variable: string,
  latSize = LAT,
  lonSize = LON
): Float32Array {
  const delta = new Float32Array(latSize * lonSize);
  if (perturbations.length === 0) return delta;
  const tDays = leadHours / 24.0;
  const varScale = variable === 'Z500' ? 1.0 : variable === 'T850' ? 0.042 : variable === 'MSLP' ? 0.085 : 0.065;

  for (const p of perturbations) {
    // Eastward advection speed depends on latitude (mid-lat westerlies faster)
    const jetSpeed = 9.0 + 17.5 * Math.exp(-Math.pow((Math.abs(p.latDeg) - 42) / 18, 2));
    const centerLon = (p.lonDeg + jetSpeed * tDays) % 360;
    const spreadLon = 11.5 + tDays * 4.8;
    const spreadLat = 9.5 + tDays * 2.2;

    for (let i = 0; i < latSize; i++) {
      const lat = rowToLat(i, latSize);
      const dLat = lat - p.latDeg;
      const latEnv = Math.exp(-(dLat * dLat) / (2 * spreadLat * spreadLat));
      if (latEnv < 0.01) continue;

      for (let j = 0; j < lonSize; j++) {
        const lon = colToLon(j, lonSize);
        const dLon = wrapLonDist(lon, centerLon);
        // Primary advected anomaly
        const primary =
          p.ampMeters *
          (1 + 0.09 * Math.min(tDays, 4)) *
          Math.exp(-(dLon * dLon) / (2 * spreadLon * spreadLon)) *
          latEnv;

        // Downstream dispersive Rossby trough/ridge wave train (group velocity > phase)
        let waveTrain = 0;
        if (tDays > 0.25) {
          const downstreamDist = dLon - tDays * 8.0;
          const trainEnv =
            dLon > -12 && dLon < 160
              ? Math.exp(-Math.pow(downstreamDist / (28 + tDays * 16), 2))
              : 0;
          waveTrain =
            -0.58 *
            p.ampMeters *
            Math.min(1, tDays / 2.2) *
            Math.sin((dLon * Math.PI) / 34.0) *
            trainEnv *
            latEnv;
        }
        delta[i * lonSize + j] += (primary + waveTrain) * varScale;
      }
    }
  }
  return delta;
}

export function diffFields(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] - b[i];
  return out;
}

export function addFields(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
  return out;
}

/**
 * Simplified world coastlines in [lon(0..360), lat(-90..90)] polylines
 * (clean geographic context on the equirectangular 64x32 drafting canvas).
 */
export const WORLD_COASTLINES: Array<Array<[number, number]>> = [
  // North America
  [[195,65],[208,71],[225,70],[250,69],[268,63],[280,62],[284,54],[294,52],[298,46],[290,41],[285,35],[279,25],[274,29],[263,29],[264,21],[273,21],[277,15],[281,9],[273,13],[261,17],[254,23],[247,26],[243,32],[236,38],[235,48],[228,55],[215,60],[199,59],[195,65]],
  // Greenland
  [[312,60],[303,68],[296,77],[315,82],[338,81],[342,72],[330,65],[318,60],[312,60]],
  // South America
  [[281,9],[288,12],[300,8],[310,2],[321,-5],[325,-12],[320,-22],[308,-33],[295,-42],[290,-52],[286,-54],[286,-42],[289,-30],[289,-18],[280,-5],[281,9]],
  // Eurasia (Africa + Europe + Asia)
  [[351,37],[355,44],[358,48],[3,51],[10,56],[5,62],[18,70],[36,70],[60,69],[82,73],[110,74],[140,71],[175,67],[180,63],[168,58],[160,52],[143,53],[137,43],[129,35],[122,38],[121,31],[119,23],[108,21],[109,12],[103,2],[99,15],[92,22],[88,22],[80,10],[74,15],[68,24],[58,25],[48,29],[52,25],[59,22],[44,12],[35,30],[36,36],[26,38],[20,40],[14,45],[16,39],[8,44],[3,43],[355,36],[351,37]],
  // Japan (Honshu / Hokkaido / Kyushu)
  [[130,31],[132,34],[136,34],[140,36],[142,40],[141,42],[145,44],[142,45],[139,40],[136,37],[131,34],[130,31]],
  // UK & Ireland
  [[354,50],[359,51],[359,55],[356,58],[354,56],[354,50]],
  // Africa
  [[351,35],[3,37],[11,36],[21,32],[32,31],[39,20],[43,12],[51,11],[41,-3],[40,-15],[35,-24],[28,-33],[19,-34],[15,-23],[12,-10],[9,4],[3,6],[353,5],[344,15],[347,26],[351,35]],
  // Madagascar
  [[44,-25],[47,-14],[50,-14],[48,-24],[44,-25]],
  // Indonesia / Borneo / Sumatra
  [[96,5],[105,-6],[115,-8],[109,-1],[116,6],[118,1],[111,-3],[105,0],[96,5]],
  // Australia
  [[114,-22],[122,-17],[131,-12],[137,-15],[142,-11],[146,-17],[153,-26],[151,-34],[142,-38],[132,-32],[122,-34],[115,-34],[114,-22]],
  // New Zealand
  [[167,-46],[172,-42],[176,-37],[178,-38],[174,-43],[167,-46]],
  // Antarctica
  [[0,-70],[35,-71],[70,-68],[110,-66],[150,-68],[180,-74],[220,-73],[260,-71],[295,-66],[315,-74],[345,-72],[360,-70]],
];
