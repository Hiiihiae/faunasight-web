(() => {
  "use strict";

  const MODEL_URL = "./models/faunanet_384.onnx?v=5";
  const META_URL = "./models/meta.json?v=5";
  const SMOOTHING_WINDOW = 5;
  const RESET_TIMEOUT_MS = 2500;
  const DETECT_THRESHOLD = 0.40;
  const AMBIGUOUS_TOP1_MIN = 0.25;
  const AMBIGUOUS_SUM_MIN = 0.55;

  const INFERNO_STOPS = [
    [0.0, [0, 0, 4]],
    [0.13, [31, 12, 72]],
    [0.25, [85, 15, 109]],
    [0.38, [136, 34, 106]],
    [0.5, [186, 54, 85]],
    [0.63, [227, 89, 51]],
    [0.75, [249, 140, 10]],
    [0.88, [249, 201, 50]],
    [1.0, [252, 255, 164]],
  ];

  const INFERNO_LUT = (() => {
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let s0 = INFERNO_STOPS[0];
      let s1 = INFERNO_STOPS[INFERNO_STOPS.length - 1];
      for (let j = 0; j < INFERNO_STOPS.length - 1; j++) {
        if (t >= INFERNO_STOPS[j][0] && t <= INFERNO_STOPS[j + 1][0]) {
          s0 = INFERNO_STOPS[j];
          s1 = INFERNO_STOPS[j + 1];
          break;
        }
      }
      const span = s1[0] - s0[0] || 1;
      const alpha = (t - s0[0]) / span;
      lut[i * 3] = Math.round(s0[1][0] + (s1[1][0] - s0[1][0]) * alpha);
      lut[i * 3 + 1] = Math.round(s0[1][1] + (s1[1][1] - s0[1][1]) * alpha);
      lut[i * 3 + 2] = Math.round(s0[1][2] + (s1[1][2] - s0[1][2]) * alpha);
    }
    return lut;
  })();

  const brandSub = document.getElementById("brandSub");
  const statusPill = document.getElementById("statusPill");
  const cameraWrap = document.getElementById("cameraWrap");
  const video = document.getElementById("video");
  const photoPreview = document.getElementById("photoPreview");
  const reticle = document.getElementById("reticle");
  const tapHint = document.getElementById("tapHint");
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
  const modeAutoBtn = document.getElementById("modeAutoBtn");
  const modeTapBtn = document.getElementById("modeTapBtn");
  const cooldownGroup = document.getElementById("cooldownGroup");
  const cooldownBtns = Array.from(document.querySelectorAll(".cd-chip"));
  const switchBtn = document.getElementById("switchBtn");
  const pauseBtn = document.getElementById("pauseBtn");
  const pickBtn = document.getElementById("pickBtn");
  const layerBtn = document.getElementById("layerBtn");
  const fileInput = document.getElementById("fileInput");
  const canvas = document.getElementById("captureCanvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  const layerModal = document.getElementById("layerModal");
  const layerCloseBtn = document.getElementById("layerCloseBtn");
  const layerLatency = document.getElementById("layerLatency");
  const layerTop3 = document.getElementById("layerTop3");
  const overlayCanvas = document.getElementById("overlayCanvas");
  const overlayCtx = overlayCanvas.getContext("2d");
  const overlayToggle = document.getElementById("overlayToggle");
  const heatStage3Btn = document.getElementById("heatStage3Btn");
  const heatStage4Btn = document.getElementById("heatStage4Btn");
  const alphaSlider = document.getElementById("alphaSlider");
  const alphaVal = document.getElementById("alphaVal");
  const layerGrid = document.getElementById("layerGrid");
  const channelZoom = document.getElementById("channelZoom");
  const channelZoomTitle = document.getElementById("channelZoomTitle");
  const channelZoomClose = document.getElementById("channelZoomClose");
  const channelZoomCanvas = document.getElementById("channelZoomCanvas");
  const channelZoomCtx = channelZoomCanvas.getContext("2d");
  const channelZoomMeta = document.getElementById("channelZoomMeta");

  let meta = null;
  let worker = null;
  let workerHasOffscreen = false;
  let activeProvider = "wasm";
  let inputSize = 384;
  let offlineReady = false;
  let modelReady = false;

  let stream = null;
  let videoTrack = null;
  let facingMode = "environment";
  let isPaused = false;
  let isPhotoMode = false;
  let isLayerModalOpen = false;
  let lastPhotoUrl = null;
  let loadedPhotoImage = null;

  let scanMode = "auto"; // "auto" | "manual"
  let cooldownMs = 800;
  let cooldownTimer = null;
  let inFlight = false;
  let requestSeq = 0;
  const pendingMeta = new Map();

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

  // Snapshot & layer state for modal
  const snapshotCanvas = document.createElement("canvas");
  snapshotCanvas.width = 384;
  snapshotCanvas.height = 384;
  const snapshotCtx = snapshotCanvas.getContext("2d");
  let lastVizLayers = null;
  let selectedHeatKey = "stage3_mean";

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

  function clearCooldownTimer() {
    if (cooldownTimer !== null) {
      clearTimeout(cooldownTimer);
      cooldownTimer = null;
    }
  }

  function updateTapHint() {
    tapHint.hidden = !(modelReady && scanMode === "manual" && !isPhotoMode && !isPaused);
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
      updateTapHint();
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

  function getActiveCropSource() {
    if (isPhotoMode && loadedPhotoImage && loadedPhotoImage.naturalWidth > 0) {
      return {
        source: loadedPhotoImage,
        sx: 0,
        sy: 0,
        sw: loadedPhotoImage.naturalWidth,
        sh: loadedPhotoImage.naturalHeight,
      };
    }
    if (stream && video.readyState >= 2 && video.videoWidth > 0) {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const effectiveZoom = hasHardwareZoom ? 1 : currentZoom;
      const side = Math.min(vw, vh) / Math.max(1, effectiveZoom);
      return {
        source: video,
        sx: (vw - side) / 2,
        sy: (vh - side) / 2,
        sw: side,
        sh: side,
      };
    }
    return null;
  }

  async function sendCropToWorker(crop, type, metaInfo = {}) {
    const id = ++requestSeq;
    pendingMeta.set(id, metaInfo);

    if (workerHasOffscreen && typeof createImageBitmap === "function") {
      try {
        const bitmap = await createImageBitmap(
          crop.source,
          Math.round(crop.sx),
          Math.round(crop.sy),
          Math.max(1, Math.round(crop.sw)),
          Math.max(1, Math.round(crop.sh))
        );
        worker.postMessage({ type, id, bitmap }, [bitmap]);
        return;
      } catch (_) {
        // Fallback to main-thread canvas transfer below
      }
    }

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(crop.source, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, inputSize, inputSize);
    const rgba = new Uint8ClampedArray(ctx.getImageData(0, 0, inputSize, inputSize).data);
    worker.postMessage({ type, id, rgba }, [rgba.buffer]);
  }

  function scheduleNextScan(delayMs = cooldownMs) {
    clearCooldownTimer();
    if (
      !modelReady ||
      scanMode !== "auto" ||
      isPaused ||
      isPhotoMode ||
      isLayerModalOpen ||
      document.hidden ||
      inFlight
    ) {
      return;
    }
    cooldownTimer = setTimeout(() => {
      cooldownTimer = null;
      triggerLivePredict(true);
    }, delayMs);
  }

  async function triggerLivePredict(useSmoothing) {
    if (
      !modelReady ||
      inFlight ||
      isPaused ||
      isPhotoMode ||
      isLayerModalOpen ||
      document.hidden
    ) {
      return;
    }
    const crop = getActiveCropSource();
    if (!crop) {
      if (scanMode === "auto") scheduleNextScan(200);
      return;
    }

    inFlight = true;
    try {
      await sendCropToWorker(crop, "predict", { useSmoothing });
    } catch (_) {
      inFlight = false;
      if (scanMode === "auto") scheduleNextScan(cooldownMs);
    }
  }

  function renderHeatmapToCanvas(data2d, h, w, targetCtx, targetSize) {
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < data2d.length; i++) {
      const v = data2d[i];
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const span = maxV - minV || 1;

    const tmp = document.createElement("canvas");
    tmp.width = w;
    tmp.height = h;
    const tctx = tmp.getContext("2d");
    const imgData = tctx.createImageData(w, h);
    const px = imgData.data;

    for (let i = 0; i < h * w; i++) {
      const idx = Math.max(0, Math.min(255, Math.round(((data2d[i] - minV) / span) * 255)));
      px[i * 4] = INFERNO_LUT[idx * 3];
      px[i * 4 + 1] = INFERNO_LUT[idx * 3 + 1];
      px[i * 4 + 2] = INFERNO_LUT[idx * 3 + 2];
      px[i * 4 + 3] = 255;
    }
    tctx.putImageData(imgData, 0, 0);

    targetCtx.imageSmoothingEnabled = true;
    targetCtx.imageSmoothingQuality = "high";
    targetCtx.drawImage(tmp, 0, 0, targetSize, targetSize);
  }

  function drawOverlayPreview() {
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    overlayCtx.globalAlpha = 1.0;
    overlayCtx.drawImage(snapshotCanvas, 0, 0, overlayCanvas.width, overlayCanvas.height);

    if (!overlayToggle.checked || !lastVizLayers) return;
    const layer = lastVizLayers[selectedHeatKey];
    if (!layer || !layer.dims || layer.dims.length < 4) return;

    const h = layer.dims[2];
    const w = layer.dims[3];
    const alpha = Math.max(0, Math.min(0.9, Number(alphaSlider.value) / 100));

    const heatCanvas = document.createElement("canvas");
    heatCanvas.width = overlayCanvas.width;
    heatCanvas.height = overlayCanvas.height;
    renderHeatmapToCanvas(layer.data, h, w, heatCanvas.getContext("2d"), overlayCanvas.width);

    overlayCtx.save();
    overlayCtx.globalAlpha = alpha;
    overlayCtx.drawImage(heatCanvas, 0, 0);
    overlayCtx.restore();
  }

  function showChannelZoom(stageTitle, chIdx, channelData, h, w) {
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < channelData.length; i++) {
      const v = channelData[i];
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    channelZoomTitle.textContent = `${stageTitle} · Kênh #${chIdx + 1} (${h}×${w})`;
    channelZoomMeta.innerHTML =
      `Kích thước lưới: <strong>${h}×${w}</strong><br>` +
      `Min: ${minV.toFixed(3)} · Max: ${maxV.toFixed(3)}<br>` +
      `Bảng màu: Inferno 256 mức`;

    channelZoomCanvas.width = Math.max(144, w * 4);
    channelZoomCanvas.height = Math.max(144, h * 4);
    renderHeatmapToCanvas(channelData, h, w, channelZoomCtx, channelZoomCanvas.width);
    channelZoom.hidden = false;
  }

  function renderLayerGrid(layers) {
    layerGrid.innerHTML = "";
    channelZoom.hidden = true;
    const stageMeta = (meta && meta.layer_names) || [
      { key: "stem", title: "1. Stem" },
      { key: "stage2", title: "2. Stage 2" },
      { key: "stage3", title: "3. Stage 3" },
      { key: "stage4", title: "4. Stage 4" },
    ];

    stageMeta.forEach((stage) => {
      const tensor = layers[stage.key];
      if (!tensor || !tensor.dims || tensor.dims.length < 4) return;

      const cDim = tensor.dims[1];
      const h = tensor.dims[2];
      const w = tensor.dims[3];
      const stride = h * w;
      const nCols = Math.min(8, cDim);

      const rowCard = document.createElement("div");
      rowCard.className = "layer-stage-row";

      const title = document.createElement("div");
      title.className = "layer-stage-title";
      title.innerHTML = `<span>${stage.title}</span><span>${cDim} kênh · ${h}×${w}</span>`;
      rowCard.appendChild(title);

      const cellsWrap = document.createElement("div");
      cellsWrap.className = "layer-stage-cells";

      for (let ch = 0; ch < nCols; ch++) {
        const slice = tensor.data.subarray(ch * stride, (ch + 1) * stride);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "layer-cell";
        btn.title = `${stage.title} - Kênh #${ch + 1}`;

        const cellCanvas = document.createElement("canvas");
        cellCanvas.width = w;
        cellCanvas.height = h;
        renderHeatmapToCanvas(slice, h, w, cellCanvas.getContext("2d"), w);
        btn.appendChild(cellCanvas);

        btn.addEventListener("click", () => {
          showChannelZoom(stage.title, ch, slice, h, w);
        });
        cellsWrap.appendChild(btn);
      }

      rowCard.appendChild(cellsWrap);
      layerGrid.appendChild(rowCard);
    });
  }

  function openLayerInspector() {
    if (!modelReady) return;
    const crop = getActiveCropSource();
    if (!crop) return;

    clearCooldownTimer();
    isLayerModalOpen = true;
    layerBtn.disabled = true;

    snapshotCanvas.width = inputSize;
    snapshotCanvas.height = inputSize;
    snapshotCtx.imageSmoothingEnabled = true;
    snapshotCtx.imageSmoothingQuality = "high";
    snapshotCtx.drawImage(crop.source, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, inputSize, inputSize);

    overlayCanvas.width = inputSize;
    overlayCanvas.height = inputSize;
    lastVizLayers = null;
    drawOverlayPreview();

    layerLatency.textContent = "Đang trích xuất 4 tầng feature map & heatmap...";
    layerTop3.textContent = "";
    layerGrid.innerHTML = "";
    channelZoom.hidden = true;
    layerModal.hidden = false;

    sendCropToWorker(crop, "viz").catch((err) => {
      layerLatency.textContent = `Lỗi trích xuất: ${err.message || err}`;
      layerBtn.disabled = false;
    });
  }

  function closeLayerInspector() {
    layerModal.hidden = true;
    isLayerModalOpen = false;
    layerBtn.disabled = !modelReady;
    resetSmoothing();
    if (scanMode === "auto") {
      scheduleNextScan(250);
    }
  }

  function handleWorkerMessage(msg) {
    if (msg.type === "progress") {
      setLoadProgress(msg.pct, msg.text);
      return;
    }

    if (msg.type === "ready") {
      activeProvider = msg.provider || "wasm";
      workerHasOffscreen = Boolean(msg.hasOffscreen);
      modelReady = true;
      layerBtn.disabled = false;
      updateStatusPill();
      labelEl.textContent =
        scanMode === "manual" ? "Chạm khung hình để quét" : "Đang chờ khung hình...";
      if (!isPhotoMode) {
        if (stream) {
          showOverlay(isPaused ? "Đã tạm dừng" : "");
        } else {
          showOverlay("Chưa có Camera — hãy bấm Chọn ảnh hoặc cấp quyền Camera.");
        }
      }
      updateTapHint();
      scheduleNextScan(150);
      return;
    }

    if (msg.type === "result") {
      const info = pendingMeta.get(msg.id) || {};
      pendingMeta.delete(msg.id);

      if (msg.mode === "predict") {
        inFlight = false;
        let finalProbs = msg.probs;
        if (info.useSmoothing) {
          const now = performance.now();
          if (now - lastFrameMs > RESET_TIMEOUT_MS) {
            probBuffer = [];
          }
          lastFrameMs = now;
          probBuffer.push(msg.probs);
          if (probBuffer.length > SMOOTHING_WINDOW) {
            probBuffer = probBuffer.slice(-SMOOTHING_WINDOW);
          }

          const avg = new Float32Array(msg.probs.length);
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
        updateUI(result, msg.latencyMs);
        if (scanMode === "auto") {
          scheduleNextScan(cooldownMs);
        }
        return;
      }

      if (msg.mode === "viz") {
        layerBtn.disabled = false;
        const result = classifyProbs(msg.probs);
        updateUI(result, msg.latencyMs);

        lastVizLayers = msg.layers;
        layerLatency.textContent = `Thời gian trích xuất: ${msg.latencyMs.toFixed(1)} ms (${activeProvider.toUpperCase()})`;
        layerTop3.innerHTML = result.top3
          .map((item, i) => `${i + 1}. <strong>${item.label}</strong> (${item.confidence.toFixed(1)}%)`)
          .join("<br>");

        drawOverlayPreview();
        renderLayerGrid(msg.layers);
        return;
      }
    }

    if (msg.type === "error") {
      if (msg.id) pendingMeta.delete(msg.id);
      if (msg.mode === "init") {
        statusPill.textContent = "Lỗi tải mô hình";
        statusPill.className = "status-pill error";
        showOverlay(`Không thể tải FaunaNet-384: ${msg.message}`);
      } else if (msg.mode === "predict") {
        inFlight = false;
        if (scanMode === "auto") scheduleNextScan(cooldownMs);
      } else if (msg.mode === "viz") {
        layerBtn.disabled = false;
        layerLatency.textContent = `Lỗi trích xuất Layer: ${msg.message}`;
      }
    }
  }

  function exitPhotoMode() {
    if (!isPhotoMode) return;
    isPhotoMode = false;
    loadedPhotoImage = null;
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
    updateTapHint();
  }

  function setScanMode(nextMode) {
    scanMode = nextMode;
    modeAutoBtn.classList.toggle("active", scanMode === "auto");
    modeTapBtn.classList.toggle("active", scanMode === "manual");
    cooldownGroup.hidden = scanMode !== "auto";
    updateTapHint();
    resetSmoothing();

    if (scanMode === "auto") {
      scheduleNextScan(100);
    } else {
      clearCooldownTimer();
    }
  }

  modeAutoBtn.addEventListener("click", () => setScanMode("auto"));
  modeTapBtn.addEventListener("click", () => setScanMode("manual"));

  cooldownBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      cooldownMs = Number(btn.dataset.ms || 800);
      cooldownBtns.forEach((b) => b.classList.toggle("active", b === btn));
      if (scanMode === "auto") {
        scheduleNextScan(cooldownMs);
      }
    });
  });

  cameraWrap.addEventListener("click", (e) => {
    if (scanMode !== "manual" || isPhotoMode || isPaused || isLayerModalOpen) return;
    if (e.target.closest("#zoomBar") || e.target.closest("#backCamBtn")) return;
    triggerLivePredict(false);
  });

  switchBtn.addEventListener("click", async () => {
    switchBtn.disabled = true;
    clearCooldownTimer();
    exitPhotoMode();
    facingMode = facingMode === "environment" ? "user" : "environment";
    resetSmoothing();
    try {
      await startCamera();
    } finally {
      switchBtn.disabled = false;
    }
    scheduleNextScan(200);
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
      clearCooldownTimer();
      showOverlay("Đã tạm dừng");
    } else {
      resetSmoothing();
      showOverlay("");
      scheduleNextScan(100);
    }
    updateTapHint();
  });

  backCamBtn.addEventListener("click", () => {
    exitPhotoMode();
    if (isPaused) {
      isPaused = false;
      pauseBtn.textContent = "Tạm dừng";
      pauseBtn.classList.remove("paused");
      showOverlay("");
    }
    updateTapHint();
    scheduleNextScan(150);
  });

  pickBtn.addEventListener("click", () => {
    fileInput.value = "";
    fileInput.click();
  });

  fileInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file || !modelReady) return;

    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = async () => {
      clearCooldownTimer();
      isPhotoMode = true;
      loadedPhotoImage = img;
      if (lastPhotoUrl) URL.revokeObjectURL(lastPhotoUrl);
      lastPhotoUrl = url;

      photoPreview.src = url;
      photoPreview.hidden = false;
      video.hidden = true;
      reticle.hidden = true;
      zoomBar.hidden = true;
      tapHint.hidden = true;
      backCamBtn.hidden = false;
      showOverlay("");
      resetSmoothing();

      try {
        await sendCropToWorker(
          { source: img, sx: 0, sy: 0, sw: img.naturalWidth, sh: img.naturalHeight },
          "predict",
          { useSmoothing: false }
        );
      } catch (_) {
        labelEl.textContent = "Lỗi xử lý ảnh";
        labelEl.className = "label empty";
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
    };
    img.src = url;
  });

  layerBtn.addEventListener("click", openLayerInspector);
  layerCloseBtn.addEventListener("click", closeLayerInspector);

  overlayToggle.addEventListener("change", drawOverlayPreview);
  heatStage3Btn.addEventListener("click", () => {
    selectedHeatKey = "stage3_mean";
    heatStage3Btn.classList.add("active");
    heatStage4Btn.classList.remove("active");
    drawOverlayPreview();
  });
  heatStage4Btn.addEventListener("click", () => {
    selectedHeatKey = "stage4_mean";
    heatStage4Btn.classList.add("active");
    heatStage3Btn.classList.remove("active");
    drawOverlayPreview();
  });
  alphaSlider.addEventListener("input", () => {
    alphaVal.textContent = `${alphaSlider.value}%`;
    drawOverlayPreview();
  });
  channelZoomClose.addEventListener("click", () => {
    channelZoom.hidden = true;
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

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearCooldownTimer();
    } else {
      resetSmoothing();
      scheduleNextScan(200);
    }
  });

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
      statusPill.textContent = "Đang tải mô hình...";
      showOverlay("Đang tải FaunaNet-384 (~47 MB) cho lần đầu...", true);

      const metaResp = await fetch(META_URL);
      if (!metaResp.ok) {
        throw new Error(`Không đọc được meta.json (${metaResp.status})`);
      }
      meta = await metaResp.json();
      inputSize = Number(meta.img_size || 384);
      const nClasses = Number(meta.num_classes || meta.classes.length);
      brandSub.textContent = `${meta.model_name || "FaunaNet-384"} · ${nClasses} lớp · ${inputSize}×${inputSize} · Offline AI`;

      canvas.width = inputSize;
      canvas.height = inputSize;

      worker = new Worker("./inference.worker.js");
      worker.onmessage = (event) => handleWorkerMessage(event.data);
      worker.onerror = (err) => {
        statusPill.textContent = "Lỗi Worker AI";
        statusPill.className = "status-pill error";
        showOverlay(`Lỗi Web Worker: ${err.message || err}`);
      };

      worker.postMessage({
        type: "init",
        modelUrl: new URL(MODEL_URL, window.location.href).href,
        wasmPaths: new URL("./vendor/ort/", window.location.href).href,
        meta,
      });
    } catch (err) {
      statusPill.textContent = "Lỗi tải mô hình";
      statusPill.className = "status-pill error";
      showOverlay(`Không thể tải FaunaNet-384: ${err.message || err}`);
    }

    await camPromise;
  })();
})();
