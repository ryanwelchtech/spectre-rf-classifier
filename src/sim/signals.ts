/**
 * Synthetic RF signal generator.
 *
 * Produces baseband complex (IQ) waveforms for a set of digital and analog
 * modulation schemes, corrupted with additive white Gaussian noise at a
 * controllable SNR. This is the same idea behind the well-known RadioML
 * benchmark datasets used for ML-based modulation recognition — we generate
 * it on the fly so the whole pipeline (data -> train -> infer) runs in the
 * browser with no downloads.
 *
 * Each example is a window of WINDOW complex samples, returned as a
 * [WINDOW, 2] real tensor-friendly array (channel 0 = I, channel 1 = Q).
 */

export const WINDOW = 128;
/** Samples per symbol — controls the symbol rate relative to sample rate. */
const SPS = 8;

export const MODULATIONS = ['BPSK', 'QPSK', 'QAM16', 'GFSK', 'AM-DSB'] as const;
export type Modulation = (typeof MODULATIONS)[number];

/** Human-facing description used in the UI. */
export const MOD_INFO: Record<Modulation, string> = {
  BPSK: 'Binary phase-shift keying — 1 bit/symbol, robust low-rate link',
  QPSK: 'Quadrature PSK — 2 bits/symbol, common in datalinks/satcom',
  QAM16: '16-QAM — 4 bits/symbol, high-throughput amplitude+phase',
  GFSK: 'Gaussian FSK — used by Bluetooth and many drone C2 links',
  'AM-DSB': 'Analog AM double-sideband — legacy voice/telemetry',
};

function randn(): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

interface Complex {
  i: Float32Array;
  q: Float32Array;
}

/** Root-raised-cosine-ish pulse shaping via a simple Gaussian filter kernel. */
function gaussianKernel(width: number, bt: number): Float32Array {
  const k = new Float32Array(width);
  const sigma = Math.sqrt(Math.log(2)) / (2 * Math.PI * bt);
  let sum = 0;
  const mid = (width - 1) / 2;
  for (let n = 0; n < width; n++) {
    const t = (n - mid) / SPS;
    k[n] = Math.exp(-(t * t) / (2 * sigma * sigma));
    sum += k[n];
  }
  for (let n = 0; n < width; n++) k[n] /= sum;
  return k;
}

function upsampleSymbols(symI: number[], symQ: number[]): Complex {
  const len = symI.length * SPS;
  const i = new Float32Array(len);
  const q = new Float32Array(len);
  for (let s = 0; s < symI.length; s++) {
    i[s * SPS] = symI[s];
    q[s * SPS] = symQ[s];
  }
  return { i, q };
}

function convolveReal(x: Float32Array, k: Float32Array): Float32Array {
  const out = new Float32Array(x.length);
  const half = Math.floor(k.length / 2);
  for (let n = 0; n < x.length; n++) {
    let acc = 0;
    for (let m = 0; m < k.length; m++) {
      const idx = n - m + half;
      if (idx >= 0 && idx < x.length) acc += x[idx] * k[m];
    }
    out[n] = acc;
  }
  return out;
}

const BPSK_MAP = [
  [1, 0],
  [-1, 0],
];
const QPSK_MAP = [
  [1, 1],
  [-1, 1],
  [-1, -1],
  [1, -1],
].map(([a, b]) => [a / Math.SQRT2, b / Math.SQRT2]);

function qam16Map(): number[][] {
  const levels = [-3, -1, 1, 3];
  const pts: number[][] = [];
  for (const a of levels) for (const b of levels) pts.push([a, b]);
  const norm = Math.sqrt(10); // average power of 16-QAM
  return pts.map(([a, b]) => [a / norm, b / norm]);
}
const QAM16_MAP = qam16Map();

/** Number of symbols needed to fill a WINDOW-length sample window. */
const NSYM = Math.ceil(WINDOW / SPS) + 8;

function digitalPSK(map: number[][]): Complex {
  const symI: number[] = [];
  const symQ: number[] = [];
  for (let s = 0; s < NSYM; s++) {
    const c = map[Math.floor(Math.random() * map.length)];
    symI.push(c[0]);
    symQ.push(c[1]);
  }
  const up = upsampleSymbols(symI, symQ);
  const k = gaussianKernel(SPS * 4, 0.5);
  return { i: convolveReal(up.i, k), q: convolveReal(up.q, k) };
}

function gfsk(): Complex {
  // Frequency modulation of a random bit stream; phase = integral of freq.
  const k = gaussianKernel(SPS * 3, 0.35);
  const freq = new Float32Array(NSYM * SPS);
  for (let s = 0; s < NSYM; s++) {
    const bit = Math.random() < 0.5 ? 1 : -1;
    for (let j = 0; j < SPS; j++) freq[s * SPS + j] = bit;
  }
  const smooth = convolveReal(freq, k);
  const len = smooth.length;
  const i = new Float32Array(len);
  const q = new Float32Array(len);
  let phase = 0;
  const h = 0.5; // modulation index
  for (let n = 0; n < len; n++) {
    phase += (Math.PI * h * smooth[n]) / SPS;
    i[n] = Math.cos(phase);
    q[n] = Math.sin(phase);
  }
  return { i, q };
}

function amDsb(): Complex {
  // Analog message (sum of tones) amplitude-modulating a carrier.
  const len = NSYM * SPS;
  const i = new Float32Array(len);
  const q = new Float32Array(len);
  const f1 = 0.02 + Math.random() * 0.03;
  const f2 = 0.05 + Math.random() * 0.05;
  const phi = Math.random() * 2 * Math.PI;
  for (let n = 0; n < len; n++) {
    const msg = 0.6 * Math.sin(2 * Math.PI * f1 * n) + 0.4 * Math.sin(2 * Math.PI * f2 * n + phi);
    const env = 1 + 0.8 * msg; // DSB with carrier
    i[n] = env;
    q[n] = 0;
  }
  return { i, q };
}

function makeClean(mod: Modulation): Complex {
  switch (mod) {
    case 'BPSK':
      return digitalPSK(BPSK_MAP);
    case 'QPSK':
      return digitalPSK(QPSK_MAP);
    case 'QAM16':
      return digitalPSK(QAM16_MAP);
    case 'GFSK':
      return gfsk();
    case 'AM-DSB':
      return amDsb();
  }
}

/** Normalize to unit average power, then add AWGN for the requested SNR. */
function addNoiseAndNormalize(sig: Complex, snrDb: number): Complex {
  // Random offset window into the generated signal to decorrelate examples.
  const off = Math.floor(Math.random() * (sig.i.length - WINDOW));
  const i = sig.i.slice(off, off + WINDOW);
  const q = sig.q.slice(off, off + WINDOW);
  let power = 0;
  for (let n = 0; n < WINDOW; n++) power += i[n] * i[n] + q[n] * q[n];
  power /= WINDOW;
  const scale = power > 0 ? 1 / Math.sqrt(power) : 1;
  const snr = Math.pow(10, snrDb / 10);
  const noiseStd = Math.sqrt(1 / (2 * snr));
  const oi = new Float32Array(WINDOW);
  const oq = new Float32Array(WINDOW);
  for (let n = 0; n < WINDOW; n++) {
    oi[n] = i[n] * scale + randn() * noiseStd;
    oq[n] = q[n] * scale + randn() * noiseStd;
  }
  return { i: oi, q: oq };
}

export interface Sample {
  /** Flattened [WINDOW*2] interleaved I,Q for tensor construction. */
  iq: Float32Array;
  label: number;
  mod: Modulation;
  snrDb: number;
}

export function generateSample(mod: Modulation, snrDb: number): Sample {
  const noisy = addNoiseAndNormalize(makeClean(mod), snrDb);
  const iq = new Float32Array(WINDOW * 2);
  for (let n = 0; n < WINDOW; n++) {
    iq[n * 2] = noisy.i[n];
    iq[n * 2 + 1] = noisy.q[n];
  }
  return { iq, label: MODULATIONS.indexOf(mod), mod, snrDb };
}

/** For the UI: return separate I and Q arrays plus per-sample constellation. */
export function generateInspectable(mod: Modulation, snrDb: number): {
  I: Float32Array;
  Q: Float32Array;
} {
  const s = generateSample(mod, snrDb);
  const I = new Float32Array(WINDOW);
  const Q = new Float32Array(WINDOW);
  for (let n = 0; n < WINDOW; n++) {
    I[n] = s.iq[n * 2];
    Q[n] = s.iq[n * 2 + 1];
  }
  return { I, Q };
}

export interface Dataset {
  x: Float32Array; // [n, WINDOW, 2] flattened
  y: Int32Array; // [n] class indices
  n: number;
}

/** Build a labeled dataset spanning all modulations and an SNR range. */
export function buildDataset(perClass: number, snrRange: [number, number]): Dataset {
  const n = perClass * MODULATIONS.length;
  const x = new Float32Array(n * WINDOW * 2);
  const y = new Int32Array(n);
  let idx = 0;
  for (let c = 0; c < MODULATIONS.length; c++) {
    for (let k = 0; k < perClass; k++) {
      const snr = snrRange[0] + Math.random() * (snrRange[1] - snrRange[0]);
      const s = generateSample(MODULATIONS[c], snr);
      x.set(s.iq, idx * WINDOW * 2);
      y[idx] = c;
      idx++;
    }
  }
  return { x, y, n };
}
