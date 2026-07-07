# SPECTRE — RF Modulation Classifier (browser-trained 1D CNN)

An in-browser electronic-warfare demo: synthetic RF signals are generated as complex IQ waveforms, a 1D convolutional neural network is **trained live in your browser** to recognize the modulation scheme from the raw IQ, and the trained model classifies new signals in real time — with a constellation/time-domain inspector and an SNR slider to watch confidence degrade under jamming. No data leaves the page; the whole data → train → infer loop runs client-side on TensorFlow.js.

**Live demo:** https://spectre-rf-classifier.vercel.app

![SPECTRE demo](docs/demo.gif)

> Synthetic, unclassified textbook signal models (RadioML-style) for portfolio demonstration only.

---

## Why this exists

Modulation recognition — deciding *what kind* of signal you're looking at from raw IQ, without prior knowledge of the emitter — is a foundational electronic-warfare and SIGINT task, and it's exactly where ML has displaced hand-built feature detectors over the last decade. This project implements the full modern pipeline end to end (signal synthesis, a learned classifier, and evaluation) as a self-contained neural network you can watch train, which is a far stronger portfolio signal than a static notebook: it proves the model works, live, on hardware you don't control.

## High-level architecture

```mermaid
flowchart LR
    subgraph Gen["Signal synthesis (in-browser)"]
        SYM[Random symbols /<br/>message] --> MOD[Modulator<br/>BPSK · QPSK · QAM16 · GFSK · AM-DSB]
        MOD --> PULSE[Pulse shaping<br/>Gaussian filter]
        PULSE --> AWGN[Normalize power +<br/>add AWGN at target SNR]
        AWGN --> IQ[IQ window<br/>128 complex samples]
    end

    subgraph Data["Dataset assembly"]
        IQ --> DS[Labeled tensor<br/>N × 128 × 2, SNR −2…18 dB]
    end

    subgraph Model["1D CNN (TensorFlow.js)"]
        DS --> C1[Conv1D 24×7 + ReLU] --> P1[MaxPool] --> C2[Conv1D 32×5 + ReLU]
        C2 --> P2[MaxPool] --> C3[Conv1D 48×3 + ReLU] --> GAP[GlobalAvgPool]
        GAP --> D1[Dense 48 + Dropout] --> OUT[Dense 5 softmax]
    end

    subgraph UI["Live UI (React + Canvas)"]
        OUT --> TRAINVIZ[Training curves<br/>train/val accuracy]
        OUT --> CONF[Confusion matrix<br/>held-out test set]
        OUT --> INFER[Real-time inference<br/>on inspected signal]
        IQ --> SCOPE[Constellation +<br/>time-domain scopes]
    end
```

### Module map

| Module | Responsibility |
|---|---|
| [`src/sim/signals.ts`](src/sim/signals.ts) | IQ synthesis for 5 modulations, pulse shaping, power normalization, AWGN, dataset builder |
| [`src/sim/model.ts`](src/sim/model.ts) | 1D CNN definition, training loop, single-sample inference, confusion-matrix evaluation |
| [`src/App.tsx`](src/App.tsx) | Training controls, live accuracy chart, confusion matrix, constellation/time scopes, prediction bars |

## Low-level technical detail

### 1. Signal synthesis — physically-motivated, not cartoons

Each modulation is generated the way it actually works, not faked:

- **BPSK / QPSK / 16-QAM** — random symbols drawn from the constellation, upsampled to 8 samples/symbol, then **Gaussian pulse-shaped** to band-limit the spectrum (a stand-in for the root-raised-cosine filtering in real links). 16-QAM is power-normalized by √10, its true average symbol energy.
- **GFSK** — a random bit stream frequency-modulates the carrier with modulation index 0.5 after Gaussian smoothing; phase is the running integral of instantaneous frequency. This is the family Bluetooth and many drone C2 links use.
- **AM-DSB** — a two-tone analog message amplitude-modulates a carrier with a residual carrier term.

Every example is then power-normalized to unity and corrupted with **additive white Gaussian noise** sized to a randomly-drawn SNR in [−2, 18] dB, so the model must be robust across the whole range — the noise variance is `σ² = 1/(2·SNR_linear)` per quadrature.

### 2. Why a 1D CNN on raw IQ

The input is `[128, 2]` — 128 complex samples as two real channels (I and Q). Feeding **raw IQ** (rather than hand-computed features like spectral moments or cyclostationary statistics) lets the convolutional filters *learn* matched-filter-like feature detectors directly from data — the approach that made ML modulation recognition competitive. The network is deliberately compact (~30k parameters): three stacked temporal convolutions with widening receptive fields (7→5→3) and pooling, then **global average pooling** (which makes the classifier robust to where in the window a symbol transition lands) and a small dense head. It trains to useful accuracy in well under a minute in a browser tab.

### 3. Training

Standard supervised training via `model.fit` with Adam (lr 1e-3), categorical cross-entropy, batch size 64, 12 epochs, with `tf.nextFrame()` yields between epochs so the UI repaints the live accuracy curve. ~1,400 training examples are generated fresh each run — because synthesis is free, there is effectively no fixed dataset to overfit to, and a separate held-out test set is generated for the confusion matrix.

### 4. What the results actually show

Typical run: **~85% test accuracy across 5 classes** (chance = 20%), with the expected structure that makes it a credible demo rather than a toy:

- **Accuracy rises with SNR** (~87% at 14–18 dB vs ~75% at −4–0 dB) — exactly what a real classifier does as a target moves closer or jamming lifts.
- **16-QAM is the hardest class** (lowest recall) because its dense amplitude/phase constellation collapses under noise first — the same failure mode seen in the literature. BPSK, GFSK, and AM-DSB are near-perfectly separable.

The SNR slider in the inspector makes this tangible: drag it down and watch the prediction bars lose confidence and eventually flip, the software analog of a signal fading into the noise floor.

## Running locally

```bash
npm install
npm run dev      # http://localhost:5173
npm run build
```

**Things to try:** train the model, then sweep the SNR slider on a 16-QAM signal and watch it get confused with QPSK at low SNR · compare the crisp BPSK constellation to the smeared GFSK phase circle · retrain and note the confusion matrix stays diagonal except for the PSK/QAM confusions.

## Honest scope

Simplifications with clear upgrade paths: 5 modulations (real systems handle 20+ including higher-order QAM and OFDM), Gaussian rather than true RRC pulse shaping, no carrier frequency/phase offset or multipath fading, and a compact CNN rather than a ResNet/transformer. The pipeline boundaries are drawn so a larger class set, channel impairments, or a deeper model drop in without touching the UI.

## License

MIT — © Ryan Welch
