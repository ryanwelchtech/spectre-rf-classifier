import { useEffect, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import { buildModel, EpochLog, evaluate, predictOne, trainModel } from './sim/model';
import {
  buildDataset,
  generateInspectable,
  generateSample,
  MOD_INFO,
  MODULATIONS,
  Modulation,
  WINDOW,
} from './sim/signals';

type Phase = 'untrained' | 'training' | 'trained';

export default function App() {
  const [phase, setPhase] = useState<Phase>('untrained');
  const [logs, setLogs] = useState<EpochLog[]>([]);
  const [matrix, setMatrix] = useState<number[][] | null>(null);
  const [testAcc, setTestAcc] = useState<number | null>(null);
  const [backend, setBackend] = useState('');
  const [paramCount, setParamCount] = useState(0);

  const modelRef = useRef<tf.LayersModel>();

  // Inspector state
  const [inspMod, setInspMod] = useState<Modulation>('QPSK');
  const [inspSnr, setInspSnr] = useState(10);
  const [pred, setPred] = useState<Float32Array | null>(null);
  const constRef = useRef<HTMLCanvasElement>(null);
  const timeRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    tf.ready().then(() => setBackend(tf.getBackend()));
  }, []);

  const train = async () => {
    setPhase('training');
    setLogs([]);
    setMatrix(null);
    setTestAcc(null);
    // Give React a frame to render the "training" state before the heavy work.
    await new Promise((r) => setTimeout(r, 30));

    const trainDs = buildDataset(280, [-2, 18]);
    const valDs = buildDataset(60, [-2, 18]);
    const model = buildModel();
    modelRef.current = model;
    let params = 0;
    model.weights.forEach((w) => (params += w.shape.reduce((a: number, b) => a * (b ?? 1), 1)));
    setParamCount(params);

    await trainModel(model, trainDs, valDs, 12, (log) => {
      setLogs((prev) => [...prev, log]);
    });

    const testDs = buildDataset(120, [-2, 18]);
    const { matrix: m, acc } = evaluate(model, testDs);
    setMatrix(m);
    setTestAcc(acc);
    setPhase('trained');
    runInspector(model);
  };

  const runInspector = (model?: tf.LayersModel) => {
    const m = model ?? modelRef.current;
    const { I, Q } = generateInspectable(inspMod, inspSnr);
    drawConstellation(I, Q);
    drawTime(I, Q);
    if (m) {
      const s = generateSample(inspMod, inspSnr);
      setPred(predictOne(m, s.iq));
    }
  };

  useEffect(() => {
    runInspector();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [inspMod, inspSnr, phase]);

  const drawConstellation = (I: Float32Array, Q: Float32Array) => {
    const c = constRef.current;
    if (!c) return;
    const ctx = c.getContext('2d')!;
    const w = c.width;
    const h = c.height;
    ctx.fillStyle = '#060a12';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(80,110,150,0.25)';
    ctx.beginPath();
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
    const scale = w / 5;
    ctx.fillStyle = '#38bdf8';
    for (let n = 0; n < I.length; n++) {
      const x = w / 2 + I[n] * scale;
      const y = h / 2 - Q[n] * scale;
      ctx.beginPath();
      ctx.arc(x, y, 1.8, 0, Math.PI * 2);
      ctx.fill();
    }
  };

  const drawTime = (I: Float32Array, Q: Float32Array) => {
    const c = timeRef.current;
    if (!c) return;
    const ctx = c.getContext('2d')!;
    const w = c.width;
    const h = c.height;
    ctx.fillStyle = '#060a12';
    ctx.fillRect(0, 0, w, h);
    const plot = (arr: Float32Array, color: string) => {
      ctx.beginPath();
      for (let n = 0; n < arr.length; n++) {
        const x = (n / (WINDOW - 1)) * w;
        const y = h / 2 - (arr[n] / 3) * (h / 2);
        n === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.2;
      ctx.stroke();
    };
    plot(I, '#38bdf8');
    plot(Q, '#f472b6');
  };

  const lastLog = logs[logs.length - 1];

  return (
    <div className="app">
      <header>
        <div>
          <h1>SPECTRE</h1>
          <span className="subtitle">RF Modulation Classifier — browser-trained 1D CNN</span>
        </div>
        <div className="hstat">
          <Stat label="BACKEND" value={backend || '…'} />
          <Stat label="PARAMS" value={paramCount ? paramCount.toLocaleString() : '—'} />
          <Stat label="TEST ACC" value={testAcc !== null ? `${(testAcc * 100).toFixed(1)}%` : '—'} />
          <Stat label="CLASSES" value={String(MODULATIONS.length)} />
        </div>
      </header>

      <div className="layout">
        <div className="left">
          <section>
            <div className="sec-head">
              <h2>Training</h2>
              <button className="primary" disabled={phase === 'training'} onClick={train}>
                {phase === 'training' ? 'Training…' : phase === 'trained' ? 'Retrain model' : 'Train model'}
              </button>
            </div>
            <p className="hint">
              Generates ~1,400 synthetic IQ examples across {MODULATIONS.length} modulations at −2 to 18 dB SNR, then
              trains a 1D convolutional net entirely in your browser (no data leaves the page).
            </p>
            <TrainingChart logs={logs} />
            {lastLog && (
              <div className="epoch-row">
                epoch {lastLog.epoch}/12 · loss {lastLog.loss.toFixed(3)} · val-acc{' '}
                <b>{(lastLog.valAcc * 100).toFixed(1)}%</b>
              </div>
            )}
          </section>

          <section>
            <h2>Confusion matrix (held-out test set)</h2>
            {matrix ? (
              <ConfusionMatrix matrix={matrix} />
            ) : (
              <p className="hint">Train the model to evaluate per-class performance.</p>
            )}
          </section>
        </div>

        <div className="right">
          <section>
            <h2>Signal inspector</h2>
            <div className="controls">
              <label>
                Modulation
                <select value={inspMod} onChange={(e) => setInspMod(e.target.value as Modulation)}>
                  {MODULATIONS.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </label>
              <label className="snr">
                SNR {inspSnr} dB
                <input
                  type="range"
                  min={-4}
                  max={20}
                  step={1}
                  value={inspSnr}
                  onChange={(e) => setInspSnr(Number(e.target.value))}
                />
              </label>
              <button onClick={() => runInspector()}>New sample</button>
            </div>
            <p className="mod-desc">{MOD_INFO[inspMod]}</p>
            <div className="plots">
              <figure>
                <canvas ref={constRef} width={230} height={230} />
                <figcaption>Constellation (I vs Q)</figcaption>
              </figure>
              <figure>
                <canvas ref={timeRef} width={230} height={230} />
                <figcaption>Time domain — I (blue), Q (pink)</figcaption>
              </figure>
            </div>
          </section>

          <section>
            <h2>Model prediction</h2>
            {phase !== 'trained' ? (
              <p className="hint">Train the model, then it will classify the inspected signal in real time.</p>
            ) : (
              <div className="pred">
                {MODULATIONS.map((m, i) => {
                  const p = pred ? pred[i] : 0;
                  const isTop = pred ? i === pred.indexOf(Math.max(...pred)) : false;
                  const correct = m === inspMod;
                  return (
                    <div key={m} className="pred-row">
                      <span className={`pred-label ${isTop ? (correct ? 'hit' : 'miss') : ''}`}>{m}</span>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{
                            width: `${p * 100}%`,
                            background: isTop ? (correct ? '#4ade80' : '#f87171') : '#334155',
                          }}
                        />
                      </div>
                      <span className="pred-pct">{(p * 100).toFixed(0)}%</span>
                    </div>
                  );
                })}
                <p className="hint" style={{ marginTop: 8 }}>
                  Truth: <b>{inspMod}</b> — drag SNR down to watch confidence degrade, as a real classifier would
                  under jamming or range.
                </p>
              </div>
            )}
          </section>
        </div>
      </div>
      <footer>
        Synthetic RF generated in-browser (RadioML-style). Educational/portfolio demonstration — unclassified textbook
        modulation models. Built by Ryan Welch.
      </footer>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value}</span>
    </div>
  );
}

function TrainingChart({ logs }: { logs: EpochLog[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d')!;
    const w = c.width;
    const h = c.height;
    ctx.fillStyle = '#060a12';
    ctx.fillRect(0, 0, w, h);
    // gridlines at 25/50/75/100%
    ctx.strokeStyle = 'rgba(80,110,150,0.15)';
    ctx.fillStyle = '#475569';
    ctx.font = '9px ui-monospace, monospace';
    for (let g = 0; g <= 4; g++) {
      const y = h - (g / 4) * (h - 16) - 8;
      ctx.beginPath();
      ctx.moveTo(28, y);
      ctx.lineTo(w, y);
      ctx.stroke();
      ctx.fillText(`${g * 25}%`, 2, y + 3);
    }
    if (logs.length === 0) return;
    const maxE = 12;
    const px = (e: number) => 28 + ((e - 1) / (maxE - 1)) * (w - 34);
    const py = (v: number) => h - v * (h - 16) - 8;
    const line = (key: 'acc' | 'valAcc', color: string) => {
      ctx.beginPath();
      logs.forEach((l, i) => {
        const x = px(l.epoch);
        const y = py(l[key]);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.stroke();
    };
    line('acc', '#38bdf8');
    line('valAcc', '#4ade80');
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('train acc', 34, 12);
    ctx.fillStyle = '#4ade80';
    ctx.fillText('val acc', 96, 12);
  }, [logs]);
  return <canvas className="train-chart" ref={ref} width={380} height={150} />;
}

function ConfusionMatrix({ matrix }: { matrix: number[][] }) {
  const rowSums = matrix.map((r) => r.reduce((a, b) => a + b, 0));
  return (
    <table className="confusion">
      <thead>
        <tr>
          <th></th>
          {MODULATIONS.map((m) => (
            <th key={m}>{m}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {matrix.map((row, i) => (
          <tr key={i}>
            <th>{MODULATIONS[i]}</th>
            {row.map((v, j) => {
              const frac = rowSums[i] > 0 ? v / rowSums[i] : 0;
              const diag = i === j;
              const bg = diag
                ? `rgba(74,222,128,${0.15 + frac * 0.7})`
                : `rgba(248,113,113,${frac * 0.7})`;
              return (
                <td key={j} style={{ background: v > 0 ? bg : 'transparent' }}>
                  {v > 0 ? `${(frac * 100).toFixed(0)}` : ''}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
