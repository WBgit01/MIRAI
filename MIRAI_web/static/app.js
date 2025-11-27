document.addEventListener('DOMContentLoaded', function () {
  // Smooth scroll for anchors with data-scroll
  const scrollLinks = document.querySelectorAll('a[data-scroll]');
  scrollLinks.forEach(link => {
    link.addEventListener('click', function (e) {
      const href = this.getAttribute('href') || '';
      if (href.startsWith('#')) {
        e.preventDefault();
        const targetId = href.substring(1);
        const targetEl = document.getElementById(targetId);
        if (targetEl) {
          const offset = 72;
          const top = targetEl.getBoundingClientRect().top + window.pageYOffset - offset;
          window.scrollTo({ top, behavior: 'smooth' });
          const navbarCollapse = document.querySelector('.navbar-collapse');
          if (navbarCollapse && navbarCollapse.classList.contains('show')) {
            new bootstrap.Collapse(navbarCollapse).hide();
          }
        }
      }
    });
  });

  // update year
  const yearEl = document.getElementById('year');
  if (yearEl) yearEl.textContent = new Date().getFullYear();

  // Elements
  const input = document.getElementById('imageUpload');
  const previewCanvas = document.getElementById('previewCanvas');
  const previewImg = document.getElementById('previewImage');
  const analyzeBtn = document.getElementById('analyzeBtn');
  const resetBtn = document.getElementById('resetBtn');
  const statusText = document.getElementById('statusText');
  const previewWrap = document.getElementById('previewWrap');
  const ctx = previewCanvas.getContext('2d');

  const probValue = document.getElementById('probValue');
  const predValue = document.getElementById('predValue');
  const confValue = document.getElementById('confValue');
  const progressBar = document.getElementById('analyzeProgress');

  let currentImage = null;

  // SCAN duration (ms)
  const SCAN_DURATION = 5000;

  function fitCanvasToContainer(img) {
    const DPR = window.devicePixelRatio || 1;
    const container = previewWrap;
    const containerStyle = getComputedStyle(container);
    const paddingX = parseFloat(containerStyle.paddingLeft || 0) + parseFloat(containerStyle.paddingRight || 0);
    const maxWidth = container.clientWidth - paddingX;
    const maxHeight = 420;

    const imgAspect = img.naturalHeight / img.naturalWidth;
    let displayWidth = Math.min(maxWidth, 520);
    let displayHeight = Math.round(displayWidth * imgAspect);

    if (displayHeight > maxHeight) {
      displayHeight = maxHeight;
      displayWidth = Math.round(displayHeight / imgAspect);
    }

    previewCanvas.style.width = displayWidth + 'px';
    previewCanvas.style.height = displayHeight + 'px';

    previewCanvas.width = Math.round(displayWidth * DPR);
    previewCanvas.height = Math.round(displayHeight * DPR);

    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    return { w: displayWidth, h: displayHeight };
  }

  // Draw original image to canvas
  function drawImageToCanvas(img) {
    if (!img) return;
    const dims = fitCanvasToContainer(img);
    ctx.clearRect(0, 0, dims.w, dims.h);
    ctx.drawImage(img, 0, 0, dims.w, dims.h);
  }

  function simulatedAnalysis() {
    const DPR = window.devicePixelRatio || 1;
    const w = Math.round(previewCanvas.width / DPR);
    const h = Math.round(previewCanvas.height / DPR);
    if (w === 0 || h === 0) return null;

    const imageData = ctx.getImageData(0, 0, w, h);
    const data = imageData.data;

    let brightest = 0;
    let brightestIdx = 0;
    let sumBrightness = 0;
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i], g = data[i + 1], b = data[i + 2];
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      sumBrightness += lum;
      if (lum > brightest) {
        brightest = lum;
        brightestIdx = i / 4;
      }
    }
    const avgBrightness = sumBrightness / (w * h);
    let tumorLikelihood_local = Math.min(100, Math.round((brightest / 255) * 95 + (avgBrightness / 255) * 5));
    let confidence_local = Math.min(100, 60 + Math.round((brightest / 255) * 40));
    const threshold = Math.max(200, Math.round(avgBrightness + 30));

    let countAbove = 0;
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i], g = data[i + 1], b = data[i + 2];
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      if (lum >= threshold) countAbove++;
    }
    const areaPerc = Math.round((countAbove / (w * h)) * 100);
    const px = brightestIdx % w;
    const py = Math.floor(brightestIdx / w);

    return {
      tumorLikelihood_local,
      confidence_local,
      areaPerc,
      brightestPoint: { x: px, y: py },
      threshold
    };
  }

  function drawOverlay(analysis) {
    const DPR = window.devicePixelRatio || 1;
    const w = Math.round(previewCanvas.width / DPR);
    const h = Math.round(previewCanvas.height / DPR);

    if (currentImage) {
      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(currentImage, 0, 0, w, h);
    }

    ctx.save();
    ctx.fillStyle = 'rgba(0,0,0,0.45)';
    ctx.fillRect(0, 0, w, h);

    const radius = Math.max(24, Math.round(Math.min(w, h) * (Math.min(40, Math.max(4, analysis.areaPerc)) / 100)));
    ctx.globalCompositeOperation = 'destination-out';
    ctx.beginPath();
    ctx.arc(analysis.brightestPoint.x, analysis.brightestPoint.y, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalCompositeOperation = 'source-over';
    ctx.restore();
  }

  // Attach scan overlay element
  let scanOverlay = previewWrap.querySelector('.scan-overlay');
  if (!scanOverlay) {
    scanOverlay = document.createElement('div');
    scanOverlay.className = 'scan-overlay';
    scanOverlay.innerHTML = `<div class="scan-shade"></div><div class="scan-line" aria-hidden="true"></div>`;
    previewWrap.appendChild(scanOverlay);
  }

  function startScanningVisual() {
    previewWrap.classList.add('scanning');
    scanOverlay.style.display = 'flex';
  }
  function stopScanningVisual() {
    previewWrap.classList.remove('scanning');
    scanOverlay.style.display = 'none';
  }

  function animateProgress(duration, onComplete) {
    const start = performance.now();
    let raf;
    function step(now) {
      const elapsed = now - start;
      const pct = Math.min(100, Math.round((elapsed / duration) * 100));
      if (progressBar) {
        progressBar.style.width = pct + '%';
        progressBar.textContent = pct + '%';
      }
      if (elapsed < duration) raf = requestAnimationFrame(step);
      else {
        if (progressBar) { progressBar.style.width = '100%'; progressBar.textContent = '100%'; }
        cancelAnimationFrame(raf);
        if (typeof onComplete === 'function') onComplete();
      }
    }
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }

  // Send file to backend /predict — returns parsed JSON or throws
  async function sendFileToPredict(file) {
    const fd = new FormData();
    fd.append('file', file, file.name);
    const resp = await fetch('/predict', { method: 'POST', body: fd });
    if (!resp.ok) {
      const txt = await resp.text();
      throw new Error(`Server error: ${resp.status} ${txt}`);
    }
    const data = await resp.json();
    return data;
  }

// Load file and render preview (robust for medical file formats)
input.addEventListener('change', function (e) {
  const file = e.target.files && e.target.files[0];
  if (!file) return;


  function isImageFile(f) {
    if (f.type && f.type.startsWith('image/')) return true;
    const ext = (f.name || '').toLowerCase();
    return /\.(jpg|jpeg|png|gif|tif|tiff)$/i.test(ext);
  }

  // ensure CSS sizing locked before drawing
  previewWrap.style.maxHeight = '420px';
  previewWrap.style.overflow = 'hidden';

  if (isImageFile(file)) {

    const reader = new FileReader();
    reader.onload = function (ev) {
      previewImg.src = ev.target.result;
      previewImg.classList.add('d-none');
      const img = new Image();
      img.onload = function () {
        currentImage = img;

        drawImageToCanvas(img);
        // reset result fields
        probValue.textContent = '—';
        predValue.textContent = '—';
        confValue.textContent = '—';
        progressBar.style.width = '0%'; progressBar.textContent = '0%';
        statusText.textContent = 'Image loaded. Click "Analyze Image" to run model.';
      };
      img.src = ev.target.result;
    };
    reader.readAsDataURL(file);
  } else {
    // Non-image medical file (DICOM/NIfTI) preview fallback:
    currentImage = null;

    // Choose a sensible CSS size so the preview area is visible but fixed
    const displayWidth = Math.min(previewWrap.clientWidth || 400, 520);
    const displayHeight = 320; // fixed preview height when no image available

    // Apply CSS dimensions
    previewCanvas.style.width = displayWidth + 'px';
    previewCanvas.style.height = displayHeight + 'px';

    // Set internal resolution for crisp rendering
    const DPR = window.devicePixelRatio || 1;
    previewCanvas.width = Math.round(displayWidth * DPR);
    previewCanvas.height = Math.round(displayHeight * DPR);
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);

    // Clear and draw a neutral placeholder message to canvas
    ctx.clearRect(0, 0, displayWidth, displayHeight);
    ctx.fillStyle = 'rgba(8,12,20,0.6)';
    ctx.fillRect(0, 0, displayWidth, displayHeight);
    ctx.fillStyle = '#cfefff';
    ctx.textAlign = 'center';
    ctx.font = '16px Poppins, Arial, sans-serif';
    ctx.fillText('Preview not available for this file type', displayWidth / 2, displayHeight / 2 - 8);
    ctx.font = '13px Poppins, Arial, sans-serif';
    ctx.fillStyle = 'rgba(255,255,255,0.72)';
    ctx.fillText('File will still be sent to server for analysis', displayWidth / 2, displayHeight / 2 + 16);

    // reset values & status
    probValue.textContent = '—';
    predValue.textContent = '—';
    confValue.textContent = '—';
    progressBar.style.width = '0%'; progressBar.textContent = '0%';
    statusText.textContent = 'File loaded (no preview). Click "Analyze Image" to send to server.';
  }
});


  // Analyze button
  analyzeBtn.addEventListener('click', async function () {
    const fileInput = input.files && input.files[0];
    if (!fileInput) {
      alert('Please upload an image first.');
      return;
    }


    if (currentImage) drawImageToCanvas(currentImage);

    // start scanning animation & progress for SCAN_DURATION
    startScanningVisual();
    statusText.textContent = 'Scanning image...';
    analyzeBtn.disabled = true;
    resetBtn.disabled = true;

    // animate progress during scan to 80% (server step will fill remaining)
    let cancelScanAnim = animateProgress(SCAN_DURATION * 0.9, () => {
      // do nothing here — we'll continue after server
    });

    await new Promise(resolve => setTimeout(resolve, SCAN_DURATION));

    statusText.textContent = 'Sending to server...';

    // send file to server (keep progress moving from 80 -> 95)
    let serverResult = null;
    try {

      let startAfter = performance.now();
      // kick off server request
      const reqPromise = sendFileToPredict(fileInput);
      
      const waitStart = performance.now();
      const incr = setInterval(() => {

        const now = performance.now();
        const elapsed = now - waitStart;

        const pct = Math.min(95, 90 + Math.floor((elapsed / 1000) * 5));
        progressBar.style.width = pct + '%';
        progressBar.textContent = pct + '%';
      }, 250);

      serverResult = await reqPromise;
      clearInterval(incr);

      progressBar.style.width = '100%';
      progressBar.textContent = '100%';
    } catch (err) {
      console.error(err);
      statusText.textContent = 'Server error during prediction.';
      alert('Prediction failed: ' + err.message);
      stopScanningVisual();
      analyzeBtn.disabled = false;
      resetBtn.disabled = false;
      return;
    }

    stopScanningVisual();

    // local simulated analysis for overlay / confidence
    const analysis = simulatedAnalysis();
    if (!analysis) {
      statusText.textContent = 'Analysis failed (invalid canvas).';
      analyzeBtn.disabled = false;
      resetBtn.disabled = false;
      return;
    }

    // draw overlay (no marker)
    drawOverlay(analysis);

    const prob = (typeof serverResult.probability === 'number') ? serverResult.probability : 0;
    const probabilityPct = Math.round(prob * 100);
    const tumorLikely = (serverResult.label === 1 || probabilityPct >= 50) ? 'Tumor probable' : 'No tumor likely';

    const combinedConfidence = Math.round((analysis.confidence_local + probabilityPct) / 2);

    // Display values in simple fields
    predValue.textContent = tumorLikely;
    probValue.textContent = probabilityPct + '%';
    confValue.textContent = combinedConfidence + '%';

    statusText.textContent = `${tumorLikely} — Model probability ${probabilityPct}% (confidence ${combinedConfidence}%).`;

    analyzeBtn.disabled = false;
    resetBtn.disabled = false;
  });

// RESET
resetBtn.addEventListener('click', function (e) {
  e.preventDefault();


  input.value = '';

  // Hide/clear the hidden image element
  previewImg.src = '';
  previewImg.classList.add('d-none');

  const displayWidth = Math.min(previewWrap.clientWidth || 480, 520);
  const displayHeight = 320;

  previewCanvas.style.width = displayWidth + 'px';
  previewCanvas.style.height = displayHeight + 'px';

  const DPR = window.devicePixelRatio || 1;
  previewCanvas.width = Math.round(displayWidth * DPR);
  previewCanvas.height = Math.round(displayHeight * DPR);
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.clearRect(0, 0, displayWidth, displayHeight);

  // Draw neutral placeholder message into the canvas
  ctx.fillStyle = 'rgba(8,12,20,0.6)';
  ctx.fillRect(0, 0, displayWidth, displayHeight);
  ctx.fillStyle = '#cfefff';
  ctx.textAlign = 'center';
  ctx.font = '16px Poppins, Arial, sans-serif';
  ctx.fillText('No image selected', displayWidth / 2, displayHeight / 2 - 8);
  ctx.font = '13px Poppins, Arial, sans-serif';
  ctx.fillStyle = 'rgba(255,255,255,0.72)';
  ctx.fillText('Upload an image or medical file to preview and analyze', displayWidth / 2, displayHeight / 2 + 16);

  // Clear any overlay and stop scanning visuals
  stopScanningVisual();

  // Reset status and results
  statusText.textContent = 'No image uploaded';
  predValue.textContent = '—';
  probValue.textContent = '—';
  confValue.textContent = '—';
  if (progressBar) { progressBar.style.width = '0%'; progressBar.textContent = '0%'; }

  // Re-enable buttons
  analyzeBtn.disabled = false;
  resetBtn.disabled = false;
});


  let resizeTimeout;
  window.addEventListener('resize', function () {
    clearTimeout(resizeTimeout);
    resizeTimeout = setTimeout(function () {
      if (currentImage) drawImageToCanvas(currentImage);
    }, 120);
  });

  // initial state
  statusText.textContent = 'No image uploaded';
  progressBar.style.width = '0%';
  progressBar.textContent = '0%';
});
