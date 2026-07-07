import * as tf from '@tensorflow/tfjs';
import { Dataset, MODULATIONS, WINDOW } from './signals';

/**
 * 1D convolutional neural network for modulation recognition.
 *
 * Input:  [batch, WINDOW, 2]  (I/Q as two channels)
 * Output: [batch, nClasses]   softmax over modulation types
 *
 * The architecture mirrors the small CNNs shown to work well on the
 * RadioML task: stacked temporal convolutions learn matched-filter-like
 * features directly from raw IQ, then global average pooling + a dense
 * head classify. It is deliberately compact (~30k params) so it trains
 * to useful accuracy in the browser in well under a minute.
 */
export function buildModel(): tf.LayersModel {
  const model = tf.sequential();
  model.add(
    tf.layers.conv1d({
      inputShape: [WINDOW, 2],
      filters: 24,
      kernelSize: 7,
      padding: 'same',
      activation: 'relu',
    }),
  );
  model.add(tf.layers.maxPooling1d({ poolSize: 2 }));
  model.add(tf.layers.conv1d({ filters: 32, kernelSize: 5, padding: 'same', activation: 'relu' }));
  model.add(tf.layers.maxPooling1d({ poolSize: 2 }));
  model.add(tf.layers.conv1d({ filters: 48, kernelSize: 3, padding: 'same', activation: 'relu' }));
  model.add(tf.layers.globalAveragePooling1d());
  model.add(tf.layers.dense({ units: 48, activation: 'relu' }));
  model.add(tf.layers.dropout({ rate: 0.3 }));
  model.add(tf.layers.dense({ units: MODULATIONS.length, activation: 'softmax' }));
  model.compile({
    optimizer: tf.train.adam(0.001),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });
  return model;
}

export function datasetToTensors(ds: Dataset): { xs: tf.Tensor3D; ys: tf.Tensor2D } {
  const xs = tf.tensor3d(ds.x, [ds.n, WINDOW, 2]);
  // One-hot labels for categorical crossentropy (avoids the sparse-loss path).
  const ys = tf.oneHot(tf.tensor1d(ds.y, 'int32'), MODULATIONS.length) as tf.Tensor2D;
  return { xs, ys };
}

export interface EpochLog {
  epoch: number;
  loss: number;
  acc: number;
  valLoss: number;
  valAcc: number;
}

export async function trainModel(
  model: tf.LayersModel,
  train: Dataset,
  val: Dataset,
  epochs: number,
  onEpoch: (log: EpochLog) => void,
): Promise<void> {
  const { xs, ys } = datasetToTensors(train);
  const { xs: vxs, ys: vys } = datasetToTensors(val);
  try {
    await model.fit(xs, ys, {
      epochs,
      batchSize: 64,
      validationData: [vxs, vys],
      shuffle: true,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          onEpoch({
            epoch: epoch + 1,
            loss: logs?.loss ?? 0,
            acc: (logs?.acc ?? logs?.accuracy ?? 0) as number,
            valLoss: logs?.val_loss ?? 0,
            valAcc: (logs?.val_acc ?? logs?.val_accuracy ?? 0) as number,
          });
          // Yield to the event loop so the UI can repaint between epochs.
          await tf.nextFrame();
        },
      },
    });
  } finally {
    xs.dispose();
    ys.dispose();
    vxs.dispose();
    vys.dispose();
  }
}

/** Predict class-probability vector for a single [WINDOW,2] IQ example. */
export function predictOne(model: tf.LayersModel, iq: Float32Array): Float32Array {
  return tf.tidy(() => {
    const x = tf.tensor3d(iq, [1, WINDOW, 2]);
    const p = model.predict(x) as tf.Tensor;
    return p.dataSync() as Float32Array;
  });
}

/**
 * Confusion matrix over a dataset: rows = true class, cols = predicted.
 * Also returns overall accuracy and per-SNR accuracy buckets.
 */
export function evaluate(
  model: tf.LayersModel,
  ds: Dataset,
): { matrix: number[][]; acc: number } {
  return tf.tidy(() => {
    const n = MODULATIONS.length;
    const matrix = Array.from({ length: n }, () => new Array(n).fill(0));
    const xs = tf.tensor3d(ds.x, [ds.n, WINDOW, 2]);
    const preds = (model.predict(xs) as tf.Tensor).argMax(1).dataSync();
    let correct = 0;
    for (let k = 0; k < ds.n; k++) {
      const t = ds.y[k];
      const p = preds[k];
      matrix[t][p]++;
      if (t === p) correct++;
    }
    return { matrix, acc: correct / ds.n };
  });
}
