(() => {
  "use strict";

  const MODEL_URL = "./models/faunanet_384.onnx?v=4";
  const META_URL = "./models/meta.json";
  const SMOOTHING_WINDOW = 5;
  const RESET_TIMEOUT_MS = 1500;
  const DETECT_THRESHOLD = 0.40;
  const AMBIGUOUS_TOP1_MIN = 0.25;
  const AMBIGUOUS_SUM_MIN = 0.55;

  const statusPill = document.getElementById("statusPill");
  const cameraWrap = document.getElementById("cameraWrap");
  const video = document.getElementById("video");
  const photoPreview = document.getElementById("photoPreview");
  const reticle = document.getElementById("reticle");
  const backCamBtn = document.getElementById("backCamBtn");
  const zoomBar = document.getElementById("zoomBar");
  const zoomBadge = document.getElementById("zoomBadge");
  const zoomSlider = document.getElementById("zoomSlider");
  const zoom2xBtn = document.getElementById("zoom2xBtn");
  const statusOverlay = document.getElementById("statusOverlay");
  const overlayMsg = document.getElementById("overlayMsg");
  const loadProgressWrap = document.getElementById("loadProgressWrap");
  const loadFill = document.getElementById("loadFill");
  const loadDetail = document.getElementById("loadDetail");
  const labelEl = document.getElementById("labelEl");
  const subLabelEl = document.getElementById("subLabelEl");
  const confEl = document.getElementById("confEl");
  const barFill = document.getElementById("barFill");
  const top3List = document.getElementById("top3List");
  const engineEl = document.getElementById("engineEl");
  const latencyEl = document.getElementById("latencyEl");
  const switchBtn = document.getElementById("switchBtn");
  const pauseBtn = document.getElementById("pauseBtn");
  const pickBtn = document.getElementById("pickBtn");
  const fileInput = document.getElementById("fileInput");
  const canvas = document.getElementById("captureCanvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  let meta = null;
  let session = null;
  let activeProvider = "wasm";
  let inputBuffer = null;
  let inputSize = 384;
  let offlineReady = false;
  let modelReady = false;

  let stream = null;
  let videoTrack = null;
  let facingMode = "environment";
  let isPaused = false;
  let isPhotoMode = false;
  let loopGeneration = 0;
  let lastPhotoUrl = null;

  let probBuffer = [];
  let lastFrameMs = 0;

  let hasHardwareZoom = false;
  let minZoom = 1;
  let maxZoom = 4;
  let currentZoom = 1;
  let zoomApplying = false;
  let queuedZoom = null;
  let pinchStartDist = 0;
  let pinchStartZoom = 1;

  function updateStatusPill() {
    if (!modelReady) return;
    const epTag = activeProvider === "webgpu" ? "WebGPU" : "WASM";
    if (offlineReady) {
      statusPill.textContent = `Đã sẵn sàng chạy Offline · ${epTag}`;
      statusPill.className = "status-pill ready";
      engineEl.textContent = `Engine: ${epTag} · Offline Ready`;
    } else {
      statusPill.textContent = `Sẵn sàng · ${epTag}`;
      statusPill.className = "status-pill ready";
      engineEl.textContent = `Engine: ${epTag} · Đang cache offline...`;
    }
  }

  function showOverlay(msg, showProgress = false) {
    if (msg) {
      overlayMsg.textContent = msg;
      loadProgressWrap.hidden = !showProgress;
      statusOverlay.classList.add("visible");
    } else {
      loadProgressWrap.hidden = true;
      statusOverlay.classList.remove("visible");
    }
  }

  function setLoadProgress(pct, detailText) {
    loadFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    loadDetail.textContent = detailText;
  }

  function resetSmoothing() {
    probBuffer = [];
    lastFrameMs = 0;
  }

  function updateVideoTransform() {
    const digitalScale = hasHardwareZoom ? 1 : currentZoom;
    const sx = facingMode === "user" ? -digitalScale : digitalScale;
    video.style.transform = `scale(${sx}, ${digitalScale})`;
  }

  function updateZoomUI() {
    zoomBadge.textContent = `${currentZoom.toFixed(1)}x`;
    zoomSlider.value = String(currentZoom);
    zoom2xBtn.style.display = maxZoom >= 2 ? "inline-block" : "none";
    zoom2xBtn.classList.toggle("active", Math.abs(currentZoom - 2) < 0.08);
  }

  async function flushHardwareZoom() {
    if (zoomApplying || queuedZoom === null || !videoTrack || !hasHardwareZoom) return;
    zoomApplying = true;
    try {
      while (queuedZoom !== null && videoTrack && hasHardwareZoom) {
        const target = queuedZoom;
        queuedZoom = null;
        await videoTrack.applyConstraints({ advanced: [{ zoom: target }] });
      }
    } catch (_) {
      hasHardwareZoom = false;
      updateVideoTransform();
    } finally {
      zoomApplying = false;
    }
  }

  function setZoom(value) {
    const clamped = Math.min(maxZoom, Math.max(minZoom, Number(value) || minZoom));
    currentZoom = Math.round(clamped * 10) / 10;
    updateZoomUI();

    if (hasHardwareZoom && videoTrack) {
      queuedZoom = currentZoom;
      flushHardwareZoom();
    } else {
      updateVideoTransform();
    }
  }

  function initZoomForTrack(track) {
    videoTrack = track || null;
    hasHardwareZoom = false;
    minZoom = 1;
    maxZoom = 4;
    let stepZoom = 0.1;

    if (videoTrack && typeof videoTrack.getCapabilities === "function") {
      try {
        const caps = videoTrack.getCapabilities();
        if (
          caps &&
          caps.zoom &&
          typeof caps.zoom.min === "number" &&
          typeof caps.zoom.max === "number" &&
          caps.zoom.max > caps.zoom.min
        ) {
          hasHardwareZoom = true;
          minZoom = caps.zoom.min;
          maxZoom = Math.min(caps.zoom.max, 10);
          stepZoom = caps.zoom.step && caps.zoom.step > 0 ? Math.min(caps.zoom.step, 0.1) : 0.1;
        }
      } catch (_) {}
    }

    zoomSlider.min = String(minZoom);
    zoomSlider.max = String(maxZoom);
    zoomSlider.step = String(stepZoom);
    currentZoom = Math.min(maxZoom, Math.max(minZoom, 1));
    updateZoomUI();
    updateVideoTransform();
    if (hasHardwareZoom) {
      setZoom(currentZoom);
    }
  }

  function stopStream() {
    if (stream) {
      for (const track of stream.getTracks()) {
        track.stop();
      }
      stream = null;
    }
    videoTrack = null;
  }

  async function startCamera() {
    stopStream();
    if (!modelReady) {
      showOverlay(overlayMsg.textContent, true);
    } else {
      showOverlay("Đang mở camera...");
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (modelReady) {
        showOverlay("Trình duyệt không hỗ trợ Camera trực tiếp. Hãy mở qua HTTPS hoặc dùng nút Chọn ảnh.");
      }
      return;
    }

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });
    } catch (_) {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: true });
      } catch (__) {
        if (modelReady) {
          showOverlay("Không truy cập được Camera. Bạn vẫn có thể dùng nút Chọn ảnh.");
        }
        return;
      }
    }

    video.srcObject = stream;
    initZoomForTrack(stream.getVideoTracks()[0]);
    await video.play().catch(() => {});
    if (modelReady) {
      showOverlay(isPaused ? "Đã tạm dừng" : "");
    }
  }

  async function fetchModelWithProgress(url) {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} khi tải ${url}`);
    }
    const contentLength = Number(resp.headers.get("Content-Length") || 0);
    if (!resp.body || !resp.body.getReader) {
      const buf = await resp.arrayBuffer();
      setLoadProgress(100, `${(buf.byteLength / 1048576).toFixed(1)} MB`);
      return new Uint8Array(buf);
    }

    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;

      if (contentLength > 0) {
        const pct = Math.min(100, (received / contentLength) * 100);
        setLoadProgress(
          pct,
          `${pct.toFixed(0)}% · ${(received / 1048576).toFixed(1)} / ${(contentLength / 1048576).toFixed(1)} MB`
        );
      } else {
        setLoadProgress(50, `Đã tải ${(received / 1048576).toFixed(1)} MB...`);
      }
    }

    const merged = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    setLoadProgress(100, `Đã tải ${(received / 1048576).toFixed(1)} MB — Đang biên dịch mô hình...`);
    return merged;
  }

  async function hasUsableWebGPU() {
    if (!navigator.gpu || typeof navigator.gpu.requestAdapter !== "function") {
      return false;
    }
    try {
      const adapter = await navigator.gpu.requestAdapter();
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
    const warmupTensor = new ort.Tensor("float32", inputBuffer, [1, 3, inputSize, inputSize]);
    try {
      const warmOut = await sess.run({ [sess.inputNames[0]]: warmupTensor });
      const firstOut = warmOut[sess.outputNames[0]];
      if (firstOut && typeof firstOut.dispose === "function") firstOut.dispose();
    } catch (err) {
      if (typeof sess.release === "function") {
        try {
          await sess.release();
        } catch (_) {}
      }
      throw err;
    } finally {
      if (typeof warmupTensor.dispose === "function") warmupTensor.dispose();
    }
    return sess;
  }

  async function initModel() {
    statusPill.textContent = "Đang tải mô hình...";
    showOverlay("Đang tải FaunaNet-384 (~47 MB) cho lần đầu...", true);

    const metaResp = await fetch(META_URL);
    if (!metaResp.ok) {
      throw new Error(`Không đọc được meta.json (${metaResp.status})`);
    }
    meta = await metaResp.json();
    inputSize = Number(meta.img_size || 384);
    canvas.width = inputSize;
    canvas.height = inputSize;
    inputBuffer = new Float32Array(3 * inputSize * inputSize);

    const modelBytes = await fetchModelWithProgress(MODEL_URL);

    ort.env.wasm.wasmPaths = new URL("./vendor/ort/", window.location.href).href;
    ort.env.wasm.simd = true;
    ort.env.wasm.numThreads = self.crossOriginIsolated
      ? Math.min(4, navigator.hardwareConcurrency || 4)
      : 1;

    if (await hasUsableWebGPU()) {
      try {
        session = await createAndWarmupSession(modelBytes, "webgpu");
        activeProvider = "webgpu";
      } catch (_) {
        session = null;
      }
    }

    if (!session) {
      session = await createAndWarmupSession(modelBytes, "wasm");
      activeProvider = "wasm";
    }

    modelReady = true;
    updateStatusPill();
    labelEl.textContent = "Đang chờ khung hình...";
    if (!isPhotoMode) {
      if (stream) {
        showOverlay(isPaused ? "Đã tạm dừng" : "");
      } else {
        showOverlay("Chưa có Camera — hãy bấm Chọn ảnh hoặc cấp quyền Camera.");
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

  function extractInputBuffer(source, sx, sy, sw, sh) {
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(source, sx, sy, sw, sh, 0, 0, inputSize, inputSize);

    const rgba = ctx.getImageData(0, 0, inputSize, inputSize).data;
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

  function classifyProbs(probs) {
    const indices = Array.from({ length: probs.length }, (_, i) => i);
    indices.sort((a, b) => probs[b] - probs[a]);

    const top3 = indices.slice(0, 3).map((idx) => ({
      index: idx,
      raw: meta.raw_classes[idx],
      label: meta.classes[idx],
      prob: probs[idx],
      confidence: Math.round(probs[idx] * 1000) / 10,
    }));

    const top1 = top3[0];
    const top2 = top3[1];
    const bgClass = meta.background_class || "z_background";

    let state = "empty";
    let label = "Không thấy động vật";
    let subLabel = "";

    if (top1.raw !== bgClass) {
      if (top1.prob >= DETECT_THRESHOLD) {
        state = "detected";
        label = top1.label;
      } else if (
        top2 &&
        top1.prob >= AMBIGUOUS_TOP1_MIN &&
        top1.prob + top2.prob >= AMBIGUOUS_SUM_MIN &&
        top2.raw !== bgClass
      ) {
        state = "ambiguous";
        label = top1.label;
        subLabel = `Phân vân với ${top2.label}`;
      }
    }

    return {
      state,
      label,
      subLabel,
      confidence: top1.confidence,
      top3,
    };
  }

  function renderTop3(items, state) {
    top3List.innerHTML = "";
    items.forEach((item, idx) => {
      const row = document.createElement("div");
      if (idx === 0 && state === "detected") {
        row.className = "top3-row lead";
      } else if (idx === 0 && state === "ambiguous") {
        row.className = "top3-row lead warn";
      } else {
        row.className = "top3-row";
      }

      const nameEl = document.createElement("span");
      nameEl.className = "top3-name";
      nameEl.textContent = `${idx + 1}. ${item.label}`;

      const track = document.createElement("div");
      track.className = "top3-track";
      const fill = document.createElement("div");
      fill.className = "top3-fill";
      const pct = Math.max(0, Math.min(100, item.confidence));
      fill.style.width = `${pct}%`;
      track.appendChild(fill);

      const pctEl = document.createElement("span");
      pctEl.className = "top3-pct";
      pctEl.textContent = `${pct.toFixed(1)}%`;

      row.appendChild(nameEl);
      row.appendChild(track);
      row.appendChild(pctEl);
      top3List.appendChild(row);
    });
  }

  function updateUI(result, latencyMs) {
    const pctText = `${result.confidence.toFixed(1)}%`;
    labelEl.textContent = result.label;
    confEl.textContent = pctText;
    barFill.style.width = `${Math.max(0, Math.min(100, result.confidence))}%`;

    if (result.state === "detected") {
      labelEl.className = "label";
      confEl.className = "conf";
      barFill.className = "bar-fill active";
      subLabelEl.hidden = true;
    } else if (result.state === "ambiguous") {
      labelEl.className = "label";
      confEl.className = "conf warn";
      barFill.className = "bar-fill warn";
      subLabelEl.textContent = result.subLabel;
      subLabelEl.hidden = false;
    } else {
      labelEl.className = "label empty";
      confEl.className = "conf empty";
      barFill.className = "bar-fill";
      subLabelEl.hidden = true;
    }

    renderTop3(result.top3, result.state);
    latencyEl.textContent = `${latencyMs.toFixed(1)} ms`;
  }

  async function runInferenceOnSource(source, sx, sy, sw, sh, useSmoothing) {
    const t0 = performance.now();
    extractInputBuffer(source, sx, sy, sw, sh);

    const tensor = new ort.Tensor("float32", inputBuffer, [1, 3, inputSize, inputSize]);
    const outputs = await session.run({ [session.inputNames[0]]: tensor });
    const outTensor = outputs[session.outputNames[0]];
    const rawProbs = softmax(outTensor.data);

    if (typeof tensor.dispose === "function") tensor.dispose();
    if (outTensor && typeof outTensor.dispose === "function") outTensor.dispose();

    const latencyMs = performance.now() - t0;

    let finalProbs = rawProbs;
    if (useSmoothing) {
      const now = performance.now();
      if (now - lastFrameMs > RESET_TIMEOUT_MS) {
        probBuffer = [];
      }
      lastFrameMs = now;
      probBuffer.push(rawProbs);
      if (probBuffer.length >= SMOOTHING_WINDOW) {
        probBuffer = probBuffer.slice(-SMOOTHING_WINDOW);
      }

      const avg = new Float32Array(rawProbs.length);
      for (const p of probBuffer) {
        for (let i = 0; i < avg.length; i++) {
          avg[i] += p[i];
        }
      }
      const invN = 1 / probBuffer.length;
      for (let i = 0; i < avg.length; i++) {
        avg[i] *= invN;
      }
      finalProbs = avg;
    }

    const result = classifyProbs(finalProbs);
    updateUI(result, latencyMs);
  }

  async function inferenceLoop(gen) {
    while (gen === loopGeneration) {
      if (
        !modelReady ||
        isPaused ||
        isPhotoMode ||
        !stream ||
        video.readyState < 2 ||
        video.videoWidth === 0
      ) {
        await new Promise((r) => setTimeout(r, 100));
        continue;
      }

      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const effectiveZoom = hasHardwareZoom ? 1 : currentZoom;
      const side = Math.min(vw, vh) / Math.max(1, effectiveZoom);
      const sx = (vw - side) / 2;
      const sy = (vh - side) / 2;

      try {
        await runInferenceOnSource(video, sx, sy, side, side, true);
      } catch (_) {
        await new Promise((r) => setTimeout(r, 200));
      }

      await new Promise((r) => setTimeout(r, 16));
    }
  }

  function exitPhotoMode() {
    if (!isPhotoMode) return;
    isPhotoMode = false;
    photoPreview.hidden = true;
    backCamBtn.hidden = true;
    video.hidden = false;
    reticle.hidden = false;
    zoomBar.hidden = false;
    if (lastPhotoUrl) {
      URL.revokeObjectURL(lastPhotoUrl);
      lastPhotoUrl = null;
    }
    resetSmoothing();
    showOverlay(isPaused ? "Đã tạm dừng" : "");
  }

  switchBtn.addEventListener("click", async () => {
    switchBtn.disabled = true;
    const gen = ++loopGeneration;
    exitPhotoMode();
    facingMode = facingMode === "environment" ? "user" : "environment";
    resetSmoothing();
    try {
      await startCamera();
    } finally {
      switchBtn.disabled = false;
    }
    if (gen === loopGeneration) {
      inferenceLoop(gen);
    }
  });

  pauseBtn.addEventListener("click", () => {
    if (isPhotoMode) {
      exitPhotoMode();
      isPaused = false;
    } else {
      isPaused = !isPaused;
    }
    pauseBtn.textContent = isPaused ? "Tiếp tục" : "Tạm dừng";
    pauseBtn.classList.toggle("paused", isPaused);

    if (isPaused) {
      showOverlay("Đã tạm dừng");
    } else {
      resetSmoothing();
      showOverlay("");
    }
  });

  backCamBtn.addEventListener("click", () => {
    exitPhotoMode();
    if (isPaused) {
      isPaused = false;
      pauseBtn.textContent = "Tạm dừng";
      pauseBtn.classList.remove("paused");
      showOverlay("");
    }
  });

  pickBtn.addEventListener("click", () => {
    fileInput.value = "";
    fileInput.click();
  });

  fileInput.addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file || !modelReady) return;

    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = async () => {
      isPhotoMode = true;
      if (lastPhotoUrl) URL.revokeObjectURL(lastPhotoUrl);
      lastPhotoUrl = url;

      photoPreview.src = url;
      photoPreview.hidden = false;
      video.hidden = true;
      reticle.hidden = true;
      zoomBar.hidden = true;
      backCamBtn.hidden = false;
      showOverlay("");
      resetSmoothing();

      try {
        await runInferenceOnSource(img, 0, 0, img.naturalWidth, img.naturalHeight, false);
      } catch (err) {
        labelEl.textContent = "Lỗi xử lý ảnh";
        labelEl.className = "label empty";
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
    };
    img.src = url;
  });

  zoomSlider.addEventListener("input", (e) => {
    setZoom(parseFloat(e.target.value));
  });

  zoomBadge.addEventListener("click", () => {
    setZoom(1);
  });

  zoom2xBtn.addEventListener("click", () => {
    setZoom(Math.abs(currentZoom - 2) < 0.08 ? 1 : 2);
  });

  zoomBar.addEventListener("touchstart", (e) => e.stopPropagation(), { passive: true });
  zoomBar.addEventListener("touchmove", (e) => e.stopPropagation(), { passive: true });

  function touchDistance(t1, t2) {
    return Math.hypot(t2.clientX - t1.clientX, t2.clientY - t1.clientY);
  }

  cameraWrap.addEventListener(
    "touchstart",
    (e) => {
      if (!isPhotoMode && e.touches.length === 2) {
        pinchStartDist = touchDistance(e.touches[0], e.touches[1]);
        pinchStartZoom = currentZoom;
      }
    },
    { passive: true }
  );

  cameraWrap.addEventListener(
    "touchmove",
    (e) => {
      if (!isPhotoMode && e.touches.length === 2 && pinchStartDist > 0) {
        e.preventDefault();
        const dist = touchDistance(e.touches[0], e.touches[1]);
        setZoom(pinchStartZoom * (dist / pinchStartDist));
      }
    },
    { passive: false }
  );

  cameraWrap.addEventListener(
    "touchend",
    (e) => {
      if (e.touches.length < 2) {
        pinchStartDist = 0;
      }
    },
    { passive: true }
  );

  function registerServiceWorker() {
    if (!("serviceWorker" in navigator)) return;
    const hadController = Boolean(navigator.serviceWorker.controller);
    let refreshing = false;

    navigator.serviceWorker
      .register("./sw.js")
      .then((reg) => {
        reg.update().catch(() => {});
        if (navigator.serviceWorker.controller || reg.active) {
          offlineReady = true;
          updateStatusPill();
        }
        const trackWorker = (sw) => {
          if (!sw) return;
          sw.addEventListener("statechange", () => {
            if (sw.state === "activated") {
              offlineReady = true;
              updateStatusPill();
            }
          });
        };
        if (reg.installing) trackWorker(reg.installing);
        reg.addEventListener("updatefound", () => trackWorker(reg.installing));
      })
      .catch(() => {});

    navigator.serviceWorker.addEventListener("controllerchange", () => {
      offlineReady = true;
      updateStatusPill();
      if (hadController && !refreshing) {
        refreshing = true;
        window.location.reload();
      }
    });
  }

  (async () => {
    registerServiceWorker();
    const camPromise = startCamera();
    try {
      await initModel();
    } catch (err) {
      statusPill.textContent = "Lỗi tải mô hình";
      statusPill.className = "status-pill error";
      showOverlay(`Không thể tải FaunaNet-384: ${err.message || err}`);
      return;
    }
    await camPromise;
    inferenceLoop(loopGeneration);
  })();
})();
