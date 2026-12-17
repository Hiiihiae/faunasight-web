/* eslint-disable no-restricted-globals */
"use strict";

importScripts("./vendor/ort/ort.webgpu.min.js");

const VIZ_OUTPUT_KEYS = ["stem", "stage2", "stage3", "stage4", "stage3_mean", "stage4_mean"];

let meta = null;
let session = null;
let activeProvider = "wasm";
let supportsSelectiveFetch = true;
let inputSize = 384;
let inputBuffer = null;
let offscreen = null;
let offCtx = null;

function disposeOutputMap(outputs) {
  if (!outputs) return;
  for (const key of Object.keys(outputs)) {
    const tensor = outputs[key];
    if (tensor && typeof tensor.dispose === "function") {
      tensor.dispose();
    }
  }
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const probs = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    probs[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 1;
  for (let i = 0; i < probs.length; i++) {
    probs[i] *= inv;
  }
  return probs;
}

async function fetchModelWithProgress(url) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} khi tải ${url}`);
  }
  const contentLength = Number(resp.headers.get("Content-Length") || 0);
  if (!resp.body || !resp.body.getReader) {
    const buf = await resp.arrayBuffer();
    self.postMessage({
      type: "progress",
      pct: 100,
      receivedMB: buf.byteLength / 1048576,
      totalMB: buf.byteLength / 1048576,
      text: `${(buf.byteLength / 1048576).toFixed(1)} MB`,
    });
    return new Uint8Array(buf);
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  let lastPost = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;

    const now = performance.now();
    if (now - lastPost > 80) {
      lastPost = now;
      if (contentLength > 0) {
        const pct = Math.min(100, (received / contentLength) * 100);
        self.postMessage({
          type: "progress",
          pct,
          text: `${pct.toFixed(0)}% · ${(received / 1048576).toFixed(1)} / ${(contentLength / 1048576).toFixed(1)} MB`,
        });
      } else {
        self.postMessage({
          type: "progress",
          pct: 50,
          text: `Đã tải ${(received / 1048576).toFixed(1)} MB...`,
        });
      }
    }
  }

  const merged = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  self.postMessage({
    type: "progress",
    pct: 100,
    text: `Đã tải ${(received / 1048576).toFixed(1)} MB — Đang biên dịch mô hình...`,
  });
  return merged;
}

async function hasUsableWebGPU() {
  if (!self.navigator || !self.navigator.gpu || typeof self.navigator.gpu.requestAdapter !== "function") {
    return false;
  }
  try {
    const adapter = await self.navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch (_) {
    return false;
  }
}

async function createAndWarmupSession(modelBytes, provider) {
  const sess = await ort.InferenceSession.create(modelBytes, {
    executionProviders: [provider],
    graphOptimizationLevel: "all",
  });

  const inputName = sess.inputNames[0];
  const warmupTensor = new ort.Tensor("float32", inputBuffer, [1, 3, inputSize, inputSize]);
  let selective = true;
  let warmOut = null;

  try {
    try {
      warmOut = await sess.run({ [inputName]: warmupTensor }, ["logits"]);
    } catch (_) {
      selective = false;
      warmOut = await sess.run({ [inputName]: warmupTensor });
    }
    disposeOutputMap(warmOut);
  } catch (err) {
    disposeOutputMap(warmOut);
    if (typeof sess.release === "function") {
      try {
        await sess.release();
      } catch (_) {}
    }
    throw err;
  } finally {
    if (typeof warmupTensor.dispose === "function") warmupTensor.dispose();
  }

  return { sess, selective };
}

function fillInputFromRgba(rgba) {
  const plane = inputSize * inputSize;
  const [m0, m1, m2] = meta.mean;
  const invS0 = 1 / meta.std[0];
  const invS1 = 1 / meta.std[1];
  const invS2 = 1 / meta.std[2];

  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    inputBuffer[i] = (rgba[p] / 255 - m0) * invS0;
    inputBuffer[plane + i] = (rgba[p + 1] / 255 - m1) * invS1;
    inputBuffer[2 * plane + i] = (rgba[p + 2] / 255 - m2) * invS2;
  }
}

function extractRgbaFromBitmap(bitmap) {
  if (!offCtx) {
    throw new Error("Worker không hỗ trợ OffscreenCanvas.");
  }
  offCtx.imageSmoothingEnabled = true;
  offCtx.imageSmoothingQuality = "high";
  offCtx.drawImage(bitmap, 0, 0, inputSize, inputSize);
  return offCtx.getImageData(0, 0, inputSize, inputSize).data;
}

async function handleInit(msg) {
  meta = msg.meta;
  inputSize = Number(meta.img_size || 384);
  inputBuffer = new Float32Array(3 * inputSize * inputSize);

  if (typeof OffscreenCanvas !== "undefined") {
    offscreen = new OffscreenCanvas(inputSize, inputSize);
    offCtx = offscreen.getContext("2d", { willReadFrequently: true });
  }

  const modelBytes = await fetchModelWithProgress(msg.modelUrl);

  ort.env.wasm.wasmPaths = msg.wasmPaths;
  ort.env.wasm.simd = true;
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.min(4, self.navigator.hardwareConcurrency || 4)
    : 1;

  session = null;
  if (await hasUsableWebGPU()) {
    try {
      const created = await createAndWarmupSession(modelBytes, "webgpu");
      session = created.sess;
      supportsSelectiveFetch = created.selective;
      activeProvider = "webgpu";
    } catch (_) {
      session = null;
    }
  }

  if (!session) {
    const created = await createAndWarmupSession(modelBytes, "wasm");
    session = created.sess;
    supportsSelectiveFetch = created.selective;
    activeProvider = "wasm";
  }

  self.postMessage({
    type: "ready",
    provider: activeProvider,
    selectiveFetch: supportsSelectiveFetch,
    hasOffscreen: Boolean(offCtx),
  });
}

async function handleInference(msg) {
  if (!session) {
    throw new Error("ONNX session chưa sẵn sàng.");
  }

  const t0 = performance.now();
  let rgba = msg.rgba || null;
  if (msg.bitmap) {
    try {
      rgba = extractRgbaFromBitmap(msg.bitmap);
    } finally {
      if (typeof msg.bitmap.close === "function") {
        msg.bitmap.close();
      }
    }
  }

  if (!rgba) {
    throw new Error("Thiếu dữ liệu ảnh đầu vào.");
  }

  fillInputFromRgba(rgba);

  const inputName = session.inputNames[0];
  const tensor = new ort.Tensor("float32", inputBuffer, [1, 3, inputSize, inputSize]);
  const isViz = msg.type === "viz";
  let outputs = null;

  try {
    if (!isViz && supportsSelectiveFetch) {
      try {
        outputs = await session.run({ [inputName]: tensor }, ["logits"]);
      } catch (_) {
        supportsSelectiveFetch = false;
        outputs = await session.run({ [inputName]: tensor });
      }
    } else {
      outputs = await session.run({ [inputName]: tensor });
    }

    const logitsOut = outputs.logits || outputs[session.outputNames[0]];
    const probs = softmax(logitsOut.data);
    const latencyMs = performance.now() - t0;

    if (!isViz) {
      self.postMessage(
        {
          type: "result",
          id: msg.id,
          mode: "predict",
          probs,
          latencyMs,
        },
        [probs.buffer]
      );
      return;
    }

    const layers = {};
    const transfers = [probs.buffer];
    for (const key of VIZ_OUTPUT_KEYS) {
      const outTensor = outputs[key];
      if (!outTensor) continue;
      const copy = new Float32Array(outTensor.data);
      layers[key] = {
        dims: Array.from(outTensor.dims),
        data: copy,
      };
      transfers.push(copy.buffer);
    }

    self.postMessage(
      {
        type: "result",
        id: msg.id,
        mode: "viz",
        probs,
        layers,
        latencyMs,
      },
      transfers
    );
  } finally {
    if (typeof tensor.dispose === "function") tensor.dispose();
    disposeOutputMap(outputs);
  }
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || !msg.type) return;

  try {
    if (msg.type === "init") {
      await handleInit(msg);
    } else if (msg.type === "predict" || msg.type === "viz") {
      await handleInference(msg);
    }
  } catch (err) {
    if (msg.bitmap && typeof msg.bitmap.close === "function") {
      msg.bitmap.close();
    }
    self.postMessage({
      type: "error",
      id: msg.id || null,
      mode: msg.type,
      message: err && err.message ? err.message : String(err),
    });
  }
};
