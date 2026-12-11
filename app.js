(() => {
  'use strict';

  // =========================================================
  // 1. Living Botanical Canvas Background (Chlorophyll Motes)
  // =========================================================
  const bgCanvas = document.getElementById('botanical-bg');
  const ctx = bgCanvas.getContext('2d');
  let width = 0;
  let height = 0;
  let particles = [];
  let leaves = [];
  const mouse = { x: -9999, y: -9999 };

  const PARTICLE_COLORS = [
    'rgba(52, 211, 153, 0.55)',
    'rgba(163, 230, 53, 0.42)',
    'rgba(16, 185, 129, 0.48)',
    'rgba(251, 191, 36, 0.28)'
  ];

  function resizeCanvas() {
    width = bgCanvas.width = window.innerWidth;
    height = bgCanvas.height = window.innerHeight;
    initParticles();
    initLeaves();
  }

  function initParticles() {
    const count = Math.min(68, Math.max(26, Math.floor((width * height) / 24000)));
    particles = Array.from({ length: count }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      r: 1.2 + Math.random() * 2.4,
      vx: (Math.random() - 0.5) * 0.28,
      vy: -0.15 - Math.random() * 0.32,
      color: PARTICLE_COLORS[Math.floor(Math.random() * PARTICLE_COLORS.length)],
      phase: Math.random() * Math.PI * 2
    }));
  }

  function initLeaves() {
    const leafCount = Math.min(22, Math.max(10, Math.floor((width * height) / 72000)));
    leaves = Array.from({ length: leafCount }, () => {
      const depth = 0.55 + Math.random() * 0.75;
      return {
        x: Math.random() * width,
        y: Math.random() * height,
        size: (7 + Math.random() * 7) * depth,
        depth,
        vx: (Math.random() - 0.5) * 0.3,
        vy: (-0.18 - Math.random() * 0.26) * depth,
        swayPhase: Math.random() * Math.PI * 2,
        swaySpeed: 0.012 + Math.random() * 0.014,
        spin: Math.random() * Math.PI * 2,
        dSpin: (Math.random() - 0.5) * 0.012,
        tilt: Math.random() * Math.PI * 2,
        dTilt: 0.012 + Math.random() * 0.016,
        roll: Math.random() * Math.PI * 2,
        dRoll: 0.008 + Math.random() * 0.012,
        hueShift: Math.random() > 0.35 ? 'emerald' : 'lime'
      };
    });
  }

  function draw3DLeaf(leaf) {
    const tiltCos = Math.cos(leaf.tilt);
    const rollCos = Math.cos(leaf.roll);
    const scaleX = Math.abs(tiltCos) < 0.14 ? (tiltCos >= 0 ? 0.14 : -0.14) : tiltCos;
    const scaleY = Math.abs(rollCos) < 0.2 ? (rollCos >= 0 ? 0.2 : -0.2) : rollCos;

    // 3D front/back lighting based on tilt angle
    const facing = (tiltCos * rollCos + 1) * 0.5;
    const alpha = (0.28 + facing * 0.34) * Math.min(1, leaf.depth);

    ctx.save();
    ctx.translate(leaf.x, leaf.y);
    ctx.rotate(leaf.spin);
    ctx.scale(scaleX, scaleY);

    const s = leaf.size;
    const grad = ctx.createLinearGradient(-s, -s, s, s);
    if (leaf.hueShift === 'lime') {
      grad.addColorStop(0, `rgba(163, 230, 53, ${alpha})`);
      grad.addColorStop(1, `rgba(16, 185, 129, ${alpha * 0.72})`);
    } else {
      grad.addColorStop(0, `rgba(52, 211, 153, ${alpha})`);
      grad.addColorStop(1, `rgba(6, 95, 70, ${alpha * 0.85})`);
    }

    // Leaf blade silhouette
    ctx.beginPath();
    ctx.moveTo(0, -s);
    ctx.bezierCurveTo(s * 0.85, -s * 0.45, s * 0.82, s * 0.48, 0, s);
    ctx.bezierCurveTo(-s * 0.82, s * 0.48, -s * 0.85, -s * 0.45, 0, -s);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Subtle specular edge
    ctx.strokeStyle = `rgba(167, 243, 208, ${alpha * 0.55})`;
    ctx.lineWidth = 0.75;
    ctx.stroke();

    // Central midrib vein & tiny stem
    ctx.beginPath();
    ctx.moveTo(0, -s * 0.78);
    ctx.lineTo(0, s * 1.18);
    ctx.strokeStyle = `rgba(236, 253, 245, ${alpha * 0.45})`;
    ctx.lineWidth = 0.7;
    ctx.stroke();

    ctx.restore();
  }

  function animateBackground() {
    ctx.clearRect(0, 0, width, height);

    // Floating chlorophyll dots & cellular links
    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      p.phase += 0.015;
      p.x += p.vx + Math.sin(p.phase) * 0.16;
      p.y += p.vy;

      // Gentle cursor repulsion
      const dx = p.x - mouse.x;
      const dy = p.y - mouse.y;
      const dist = Math.hypot(dx, dy);
      if (dist < 130 && dist > 0) {
        const force = (130 - dist) / 130;
        p.x += (dx / dist) * force * 0.9;
        p.y += (dy / dist) * force * 0.9;
      }

      if (p.y < -12) p.y = height + 12;
      if (p.x < -12) p.x = width + 12;
      if (p.x > width + 12) p.x = -12;

      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = p.color;
      ctx.fill();

      // Subtle cellular/venation links between nearby motes
      for (let j = i + 1; j < particles.length; j++) {
        const q = particles[j];
        const linkDist = Math.hypot(p.x - q.x, p.y - q.y);
        if (linkDist < 115) {
          ctx.beginPath();
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(q.x, q.y);
          ctx.strokeStyle = `rgba(52, 211, 153, ${(1 - linkDist / 115) * 0.11})`;
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
      }
    }

    // Small 3D tumbling leaves floating alongside the dots
    for (let i = 0; i < leaves.length; i++) {
      const leaf = leaves[i];
      leaf.swayPhase += leaf.swaySpeed;
      leaf.x += leaf.vx + Math.sin(leaf.swayPhase) * 0.28;
      leaf.y += leaf.vy;
      leaf.spin += leaf.dSpin;
      leaf.tilt += leaf.dTilt;
      leaf.roll += leaf.dRoll;

      const dx = leaf.x - mouse.x;
      const dy = leaf.y - mouse.y;
      const dist = Math.hypot(dx, dy);
      if (dist < 150 && dist > 0) {
        const force = (150 - dist) / 150;
        leaf.x += (dx / dist) * force * 1.1;
        leaf.y += (dy / dist) * force * 1.1;
      }

      if (leaf.y < -28) leaf.y = height + 28;
      if (leaf.x < -28) leaf.x = width + 28;
      if (leaf.x > width + 28) leaf.x = -28;

      draw3DLeaf(leaf);
    }

    requestAnimationFrame(animateBackground);
  }

  window.addEventListener('resize', resizeCanvas);
  window.addEventListener('mousemove', (e) => {
    mouse.x = e.clientX;
    mouse.y = e.clientY;
  });
  window.addEventListener('mouseleave', () => {
    mouse.x = -9999;
    mouse.y = -9999;
  });

  resizeCanvas();
  animateBackground();

  // =========================================================
  // 2. Specimen Upload Studio Logic
  // =========================================================
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('file-input');
  const previewStage = document.getElementById('preview-stage');
  const previewImage = document.getElementById('preview-image');
  const scanBeam = document.getElementById('scan-beam');
  const microGrid = document.getElementById('micro-grid');
  const uploadError = document.getElementById('upload-error');

  const partChips = document.querySelectorAll('.part-chip');
  const viewportPartLabel = document.getElementById('viewport-part-label');
  const metaName = document.getElementById('meta-name');
  const metaDims = document.getElementById('meta-dims');
  const metaSize = document.getElementById('meta-size');
  const metaPart = document.getElementById('meta-part');
  const colorSwatches = document.getElementById('color-swatches');
  const samplerCanvas = document.getElementById('sampler-canvas');

  const toggleGridBtn = document.getElementById('toggle-grid-btn');
  const rescanBtn = document.getElementById('rescan-btn');
  const replaceBtn = document.getElementById('replace-btn');
  const clearBtn = document.getElementById('clear-btn');

  let selectedPart = 'Auto-Detect';
  let currentObjectUrl = null;

  const PART_LABELS = {
    auto: 'Auto-Detect',
    leaf: 'Leaf',
    flower: 'Flower',
    fruit: 'Fruit',
    stem: 'Stem'
  };

  // API Configuration
  const API_BASE_URL = 'http://127.0.0.1:8000';
  let currentFile = null;

  partChips.forEach((chip) => {
    chip.addEventListener('click', () => {
      partChips.forEach((c) => {
        c.classList.remove('active');
        c.setAttribute('aria-checked', 'false');
      });
      chip.classList.add('active');
      chip.setAttribute('aria-checked', 'true');

      selectedPart = PART_LABELS[chip.dataset.part] || 'Auto-Detect';
      viewportPartLabel.textContent = `SPECIMEN: ${selectedPart.toUpperCase()}`;
      metaPart.textContent = selectedPart;
    });
  });

  function showError(message) {
    uploadError.textContent = message;
    uploadError.classList.remove('hidden');
  }

  function clearError() {
    uploadError.textContent = '';
    uploadError.classList.add('hidden');
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function triggerScanBeam() {
    scanBeam.classList.remove('scanning');
    void scanBeam.offsetWidth; // restart CSS animation
    scanBeam.classList.add('scanning');
  }

  // API Analysis Function
  async function analyzeWithAPI(file) {
    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch(`${API_BASE_URL}/analyze`, {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        throw new Error(`API error: ${response.status}`);
      }

      const result = await response.json();
      displayAnalysisResults(result);
      return result;
    } catch (error) {
      console.error('Analysis failed:', error);
      showError(`AI Analysis unavailable: ${error.message}. Check if the backend server is running.`);
      return null;
    }
  }

  // Chart view state
  let lastAnalysisResult = null;
  let speciesChartMode = 'top';
  let severityChartType = 'bar';
  let riskChartType = 'line';

  const CHART_TOOLTIP_STYLE = {
    backgroundColor: 'rgba(4, 14, 10, 0.94)',
    titleColor: '#ecfdf5',
    bodyColor: '#a7f3d0',
    borderColor: 'rgba(52, 211, 153, 0.4)',
    borderWidth: 1,
    padding: 10,
    cornerRadius: 8,
    displayColors: true
  };

  function formatClassLabel(raw) {
    const idx = raw.lastIndexOf('_');
    if (idx === -1) return raw;
    const species = raw.slice(0, idx).replace(/_/g, ' ');
    const health = raw.slice(idx + 1);
    const cap = (s) => s.replace(/\b\w/g, (c) => c.toUpperCase());
    return `${cap(species)} (${cap(health)})`;
  }

  function displayAnalysisResults(result) {
    lastAnalysisResult = result;

    // Check if image is not a valid plant (low confidence or not a plant)
    if (result.classification?.error === 'low_confidence' || result.classification?.error === 'not_plant' || !result.suitable_for_analysis) {
      const errorMessage = result.classification?.message || 'Image does not appear to be a valid plant image.';
      showError(errorMessage);
      // Hide results section if shown
      const resultsSection = document.getElementById('results-section');
      resultsSection.classList.add('hidden');
      // Clear any existing charts
      if (window.confidenceChartInstance) {
        window.confidenceChartInstance.destroy();
        window.confidenceChartInstance = null;
      }
      if (window.radarChartInstance) {
        window.radarChartInstance.destroy();
        window.radarChartInstance = null;
      }
      if (window.speciesChartInstance) {
        window.speciesChartInstance.destroy();
        window.speciesChartInstance = null;
      }
      if (window.severityChartInstance) {
        window.severityChartInstance.destroy();
        window.severityChartInstance = null;
      }
      if (window.riskChartInstance) {
        window.riskChartInstance.destroy();
        window.riskChartInstance = null;
      }
      // Clear status pills
      const statusPill = document.querySelector('.status-pill');
      if (statusPill) {
        statusPill.innerHTML = '<span class="pulse-dot" style="background: #ef4444;"></span><span>Invalid Image</span>';
      }
      const datasetPill = document.querySelector('.dataset-pill');
      if (datasetPill) {
        datasetPill.innerHTML = '<span class="mono">MODEL: INACTIVE</span>';
        datasetPill.title = 'No valid plant image detected';
      }
      return;
    }

    // Show results section
    const resultsSection = document.getElementById('results-section');
    resultsSection.classList.remove('hidden');

    // Update metrics
    const plantInfo = result.plant_info || {};
    const healthStatus = (plantInfo.health_status || 'unknown').toLowerCase();
    document.getElementById('metric-species').textContent = (plantInfo.species || 'Unknown').replace(/_/g, ' ');
    document.getElementById('metric-category').textContent = plantInfo.category || 'Unknown';
    document.getElementById('metric-health').textContent = plantInfo.health_status || 'Unknown';
    document.getElementById('metric-parts').textContent = result.visible_parts?.join(', ') || 'leaf';

    // Update status badge
    const statusBadge = document.getElementById('results-status-badge');
    if (statusBadge) {
      statusBadge.textContent = healthStatus === 'healthy' ? 'HEALTHY SPECIMEN' : 'DISEASE DETECTED';
      statusBadge.classList.toggle('is-diseased', healthStatus !== 'healthy');
    }

    // Update confidence gauge
    const confidence = plantInfo.confidence || 0;
    const pct = (confidence * 100).toFixed(1) + '%';
    document.getElementById('confidence-value').textContent = pct;
    const confPill = document.getElementById('confidence-pill');
    const confSub = document.getElementById('confidence-sub');
    if (confPill) {
      confPill.textContent = confidence >= 0.75 ? 'HIGH' : confidence >= 0.45 ? 'MODERATE' : 'LOW';
    }
    if (confSub) {
      confSub.textContent = healthStatus === 'healthy' ? 'Healthy Match' : 'Symptom Match';
    }
    renderConfidenceChart(confidence, healthStatus);

    // Render Radar Chart
    renderHealthRadarChart(result);

    // Render Species / Class Breakdown Chart
    const allProbs = result.classification?.all_probabilities || {};
    renderSpeciesChart(allProbs, speciesChartMode);

    // Update severity chart
    const severity = result.severity?.severity || 'unknown';
    const severityProbs = result.severity?.all_probabilities || {};
    document.getElementById('severity-value').textContent = severity.replace(/_/g, ' ');
    renderSeverityChart(severity, severityProbs, severityChartType);

    // Update risk chart
    const risk = result.risk?.risk || 'unknown';
    const riskProbs = result.risk?.all_probabilities || {};
    document.getElementById('risk-value').textContent = risk.replace(/_/g, ' ');
    renderRiskChart(risk, riskProbs, riskChartType);

    // Update recommendations
    const recommendations = result.recommendations || [];
    const recList = document.getElementById('recommendations-list');
    recList.innerHTML = '';
    recommendations.forEach((rec) => {
      const li = document.createElement('li');
      const priority = (rec.priority || 'low').toLowerCase();
      li.className = `priority-${priority}`;
      li.innerHTML = `<strong><span>${rec.action}</span><span class="rec-priority">${priority}</span></strong><span>${rec.description}</span>`;
      recList.appendChild(li);
    });

    // Update status pill
    const statusPill = document.querySelector('.status-pill');
    if (statusPill) {
      statusPill.innerHTML = '<span class="pulse-dot" style="background: #10b981;"></span><span>Analysis Complete</span>';
    }

    // Update dataset pill
    const datasetPill = document.querySelector('.dataset-pill');
    if (datasetPill) {
      datasetPill.innerHTML = '<span class="mono">MODEL: ACTIVE</span>';
      datasetPill.title = 'AI models are processing requests';
    }
  }

  function renderConfidenceChart(confidence, healthStatus) {
    const ctx = document.getElementById('confidence-chart').getContext('2d');
    if (window.confidenceChartInstance) {
      window.confidenceChartInstance.destroy();
    }

    const grad = ctx.createLinearGradient(0, 0, 220, 0);
    if (healthStatus === 'healthy') {
      grad.addColorStop(0, '#10b981');
      grad.addColorStop(1, '#a3e635');
    } else {
      grad.addColorStop(0, '#fbbf24');
      grad.addColorStop(1, '#f87171');
    }

    const val = Math.max(0, Math.min(100, confidence * 100));
    window.confidenceChartInstance = new Chart(ctx, {
      type: 'doughnut',
      data: {
        labels: ['Confidence', 'Uncertainty'],
        datasets: [{
          data: [val, 100 - val],
          backgroundColor: [grad, 'rgba(52, 211, 153, 0.12)'],
          borderColor: ['rgba(167, 243, 208, 0.3)', 'transparent'],
          borderWidth: 1,
          borderRadius: [10, 0]
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        rotation: -120,
        circumference: 240,
        cutout: '76%',
        animation: { duration: 900, easing: 'easeOutQuart' },
        plugins: {
          legend: { display: false },
          tooltip: {
            ...CHART_TOOLTIP_STYLE,
            callbacks: {
              label: (item) => `${item.label}: ${item.parsed.toFixed(1)}%`
            }
          }
        }
      }
    });
  }

  function renderHealthRadarChart(result) {
    const ctx = document.getElementById('radar-chart').getContext('2d');
    if (window.radarChartInstance) {
      window.radarChartInstance.destroy();
    }

    const plantInfo = result.plant_info || {};
    const confidence = (plantInfo.confidence || 0) * 100;
    const allProbs = result.classification?.all_probabilities || {};
    const probValues = Object.values(allProbs).sort((a, b) => b - a);
    const margin = probValues.length >= 2 ? (probValues[0] - probValues[1]) * 100 : confidence;

    let healthySum = 0;
    let totalSum = 0;
    Object.entries(allProbs).forEach(([k, v]) => {
      totalSum += v;
      if (k.endsWith('_healthy')) healthySum += v;
    });
    const vitality = totalSum > 0
      ? (healthySum / totalSum) * 100
      : (plantInfo.health_status === 'healthy' ? 88 : 25);

    const sev = result.severity?.all_probabilities || {};
    const sevIndex = ((sev.mild || 0) * 25 + (sev.moderate || 0) * 55 + (sev.severe || 0) * 80 + (sev.critical || 0) * 100);

    const risk = result.risk?.all_probabilities || {};
    const riskIndex = ((risk.low || 0) * 20 + (risk.medium || 0) * 50 + (risk.high || 0) * 80 + (risk.very_high || 0) * 100);

    window.radarChartInstance = new Chart(ctx, {
      type: 'radar',
      data: {
        labels: ['Confidence', 'Vitality', 'Severity', 'Spread Risk', 'Certainty'],
        datasets: [{
          label: 'Diagnostic Profile',
          data: [
            Number(confidence.toFixed(1)),
            Number(vitality.toFixed(1)),
            Number(sevIndex.toFixed(1)),
            Number(riskIndex.toFixed(1)),
            Number(Math.min(100, margin * 2.5).toFixed(1))
          ],
          backgroundColor: 'rgba(16, 185, 129, 0.22)',
          borderColor: '#34d399',
          borderWidth: 2,
          pointBackgroundColor: '#a3e635',
          pointBorderColor: '#04120c',
          pointHoverRadius: 6,
          pointRadius: 4
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          r: {
            min: 0,
            max: 100,
            ticks: {
              stepSize: 25,
              display: false
            },
            grid: { color: 'rgba(52, 211, 153, 0.14)' },
            angleLines: { color: 'rgba(52, 211, 153, 0.14)' },
            pointLabels: {
              color: '#a7f3d0',
              font: { size: 11, family: 'Plus Jakarta Sans, sans-serif' }
            }
          }
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            ...CHART_TOOLTIP_STYLE,
            callbacks: {
              label: (item) => `${item.label}: ${item.parsed.r.toFixed(1)}%`
            }
          }
        }
      }
    });
  }

  function renderSpeciesChart(allProbs, mode = 'top') {
    const ctx = document.getElementById('species-chart').getContext('2d');
    if (window.speciesChartInstance) {
      window.speciesChartInstance.destroy();
    }

    const entries = Object.entries(allProbs);
    if (mode === 'split') {
      let healthyTotal = 0;
      let diseasedTotal = 0;
      entries.forEach(([k, v]) => {
        if (k.endsWith('_healthy')) healthyTotal += v;
        else diseasedTotal += v;
      });
      const total = healthyTotal + diseasedTotal || 1;

      window.speciesChartInstance = new Chart(ctx, {
        type: 'doughnut',
        data: {
          labels: ['Healthy Probability', 'Diseased Probability'],
          datasets: [{
            data: [(healthyTotal / total) * 100, (diseasedTotal / total) * 100],
            backgroundColor: ['rgba(16, 185, 129, 0.85)', 'rgba(248, 113, 113, 0.85)'],
            borderColor: ['#34d399', '#fca5a5'],
            borderWidth: 1.5,
            hoverOffset: 8
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: '58%',
          plugins: {
            legend: {
              position: 'bottom',
              labels: { color: '#d1fae5', boxWidth: 12, padding: 14 }
            },
            tooltip: {
              ...CHART_TOOLTIP_STYLE,
              callbacks: {
                label: (item) => `${item.label}: ${item.parsed.toFixed(1)}%`
              }
            }
          }
        }
      });
      return;
    }

    const top = entries.sort((a, b) => b[1] - a[1]).slice(0, 6);
    const labels = top.map(([k]) => formatClassLabel(k));
    const values = top.map(([, v]) => Number((v * 100).toFixed(2)));
    const colors = top.map(([k]) =>
      k.endsWith('_healthy') ? 'rgba(16, 185, 129, 0.85)' : 'rgba(251, 146, 60, 0.85)'
    );

    window.speciesChartInstance = new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: 'Probability',
          data: values,
          backgroundColor: colors,
          borderRadius: 6,
          barThickness: 18
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            ...CHART_TOOLTIP_STYLE,
            callbacks: {
              label: (item) => `Probability: ${item.parsed.x.toFixed(2)}%`
            }
          }
        },
        scales: {
          x: {
            beginAtZero: true,
            ticks: { color: '#9ca3af', callback: (v) => v + '%' },
            grid: { color: 'rgba(52, 211, 153, 0.08)' }
          },
          y: {
            ticks: { color: '#d1fae5', font: { size: 11 } },
            grid: { display: false }
          }
        }
      }
    });
  }

  function renderSeverityChart(currentSeverity, probabilities, chartType = 'bar') {
    const ctx = document.getElementById('severity-chart').getContext('2d');
    if (window.severityChartInstance) {
      window.severityChartInstance.destroy();
    }

    const labels = ['mild', 'moderate', 'severe', 'critical'];
    const displayLabels = labels.map((l) => l.charAt(0).toUpperCase() + l.slice(1));
    const data = labels.map((label) => Number(((probabilities[label] || 0) * 100).toFixed(1)));
    const bgColors = [
      'rgba(251, 191, 36, 0.82)',
      'rgba(251, 146, 60, 0.82)',
      'rgba(248, 113, 113, 0.85)',
      'rgba(239, 68, 68, 0.88)'
    ];
    const borderColors = labels.map((l, i) =>
      l === currentSeverity ? '#ffffff' : bgColors[i]
    );

    if (chartType === 'polarArea') {
      window.severityChartInstance = new Chart(ctx, {
        type: 'polarArea',
        data: {
          labels: displayLabels,
          datasets: [{
            data,
            backgroundColor: bgColors,
            borderColor: borderColors,
            borderWidth: 1.5
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            r: {
              beginAtZero: true,
              max: 100,
              ticks: { display: false },
              grid: { color: 'rgba(52, 211, 153, 0.14)' }
            }
          },
          plugins: {
            legend: {
              position: 'right',
              labels: { color: '#d1fae5', boxWidth: 12, padding: 12 }
            },
            tooltip: {
              ...CHART_TOOLTIP_STYLE,
              callbacks: {
                label: (item) => `${item.label}: ${item.parsed.r.toFixed(1)}%`
              }
            }
          }
        }
      });
      return;
    }

    window.severityChartInstance = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: displayLabels,
        datasets: [{
          label: 'Severity Probability',
          data,
          backgroundColor: bgColors,
          borderColor: borderColors,
          borderWidth: labels.map((l) => (l === currentSeverity ? 2 : 0)),
          borderRadius: 10,
          maxBarThickness: 54
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            ...CHART_TOOLTIP_STYLE,
            callbacks: {
              label: (item) => `${item.label}: ${item.parsed.y.toFixed(1)}%`
            }
          }
        },
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: { color: '#9ca3af', callback: (value) => value + '%' },
            grid: { color: 'rgba(52, 211, 153, 0.1)' }
          },
          x: {
            ticks: { color: '#d1fae5', font: { size: 12 } },
            grid: { display: false }
          }
        }
      }
    });
  }

  function renderRiskChart(currentRisk, probabilities, chartType = 'line') {
    const ctx = document.getElementById('risk-chart').getContext('2d');
    if (window.riskChartInstance) {
      window.riskChartInstance.destroy();
    }

    const labels = ['low', 'medium', 'high', 'very_high'];
    const displayLabels = ['Low', 'Medium', 'High', 'Very High'];
    const data = labels.map((label) => Number(((probabilities[label] || 0) * 100).toFixed(1)));
    const colors = ['#10b981', '#fbbf24', '#fb923c', '#ef4444'];

    if (chartType === 'doughnut') {
      window.riskChartInstance = new Chart(ctx, {
        type: 'doughnut',
        data: {
          labels: displayLabels,
          datasets: [{
            data,
            backgroundColor: colors,
            borderColor: '#04120c',
            borderWidth: 2,
            hoverOffset: 8
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: '58%',
          plugins: {
            legend: {
              position: 'right',
              labels: { color: '#d1fae5', boxWidth: 12, padding: 12 }
            },
            tooltip: {
              ...CHART_TOOLTIP_STYLE,
              callbacks: {
                label: (item) => `${item.label}: ${item.parsed.toFixed(1)}%`
              }
            }
          }
        }
      });
      return;
    }

    const areaGrad = ctx.createLinearGradient(0, 0, 0, 240);
    areaGrad.addColorStop(0, 'rgba(52, 211, 153, 0.42)');
    areaGrad.addColorStop(1, 'rgba(16, 185, 129, 0.02)');

    window.riskChartInstance = new Chart(ctx, {
      type: 'line',
      data: {
        labels: displayLabels,
        datasets: [{
          label: 'Risk Probability',
          data,
          fill: true,
          backgroundColor: areaGrad,
          borderColor: '#34d399',
          borderWidth: 2.5,
          tension: 0.4,
          pointBackgroundColor: colors,
          pointBorderColor: '#04120c',
          pointBorderWidth: 2,
          pointRadius: labels.map((l) => (l === currentRisk ? 8 : 5)),
          pointHoverRadius: 9
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            ...CHART_TOOLTIP_STYLE,
            callbacks: {
              label: (item) => `${item.label} Risk: ${item.parsed.y.toFixed(1)}%`
            }
          }
        },
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: { color: '#9ca3af', callback: (value) => value + '%' },
            grid: { color: 'rgba(52, 211, 153, 0.1)' }
          },
          x: {
            ticks: { color: '#d1fae5', font: { size: 12 } },
            grid: { color: 'rgba(52, 211, 153, 0.06)' }
          }
        }
      }
    });
  }

  // Interactive chart mode toggles
  document.querySelectorAll('[data-species-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-species-mode]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      speciesChartMode = btn.dataset.speciesMode;
      if (lastAnalysisResult) {
        renderSpeciesChart(lastAnalysisResult.classification?.all_probabilities || {}, speciesChartMode);
      }
    });
  });

  document.querySelectorAll('[data-severity-type]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-severity-type]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      severityChartType = btn.dataset.severityType;
      if (lastAnalysisResult) {
        renderSeverityChart(
          lastAnalysisResult.severity?.severity || 'unknown',
          lastAnalysisResult.severity?.all_probabilities || {},
          severityChartType
        );
      }
    });
  });

  document.querySelectorAll('[data-risk-type]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-risk-type]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      riskChartType = btn.dataset.riskType;
      if (lastAnalysisResult) {
        renderRiskChart(
          lastAnalysisResult.risk?.risk || 'unknown',
          lastAnalysisResult.risk?.all_probabilities || {},
          riskChartType
        );
      }
    });
  });

  function extractDominantColors(img) {
    const sampleSize = 48;
    samplerCanvas.width = sampleSize;
    samplerCanvas.height = sampleSize;
    const sCtx = samplerCanvas.getContext('2d');
    sCtx.drawImage(img, 0, 0, sampleSize, sampleSize);

    const { data } = sCtx.getImageData(0, 0, sampleSize, sampleSize);
    const buckets = new Map();

    for (let i = 0; i < data.length; i += 4) {
      const a = data[i + 3];
      if (a < 128) continue;

      // Quantize RGB to group similar botanical tones
      const r = Math.round(data[i] / 32) * 32;
      const g = Math.round(data[i + 1] / 32) * 32;
      const b = Math.round(data[i + 2] / 32) * 32;
      const key = `${Math.min(255, r)},${Math.min(255, g)},${Math.min(255, b)}`;
      buckets.set(key, (buckets.get(key) || 0) + 1);
    }

    const topColors = [...buckets.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
      .map(([rgb]) => {
        const [r, g, b] = rgb.split(',').map(Number);
        const hex =
          '#' +
          [r, g, b]
            .map((v) => v.toString(16).padStart(2, '0'))
            .join('')
            .toUpperCase();
        return { rgb: `rgb(${r}, ${g}, ${b})`, hex };
      });

    colorSwatches.innerHTML = '';
    topColors.forEach(({ rgb, hex }) => {
      const swatch = document.createElement('div');
      swatch.className = 'swatch';
      swatch.style.backgroundColor = rgb;
      swatch.title = `${hex} (${rgb})`;
      colorSwatches.appendChild(swatch);
    });
  }

  function handleFile(file) {
    clearError();

    if (!file) return;
    if (!file.type || !file.type.startsWith('image/')) {
      showError('Please upload a valid image file (JPG, PNG, WEBP, etc.) of your plant specimen.');
      return;
    }

    currentFile = file;

    if (currentObjectUrl) {
      URL.revokeObjectURL(currentObjectUrl);
    }
    currentObjectUrl = URL.createObjectURL(file);

    previewImage.onload = () => {
      metaName.textContent = file.name || 'pasted-specimen.png';
      metaName.title = file.name || 'pasted-specimen.png';
      metaDims.textContent = `${previewImage.naturalWidth} × ${previewImage.naturalHeight} px`;
      metaSize.textContent = formatBytes(file.size);
      metaPart.textContent = selectedPart;
      viewportPartLabel.textContent = `SPECIMEN: ${selectedPart.toUpperCase()}`;

      extractDominantColors(previewImage);

      dropzone.classList.add('hidden');
      previewStage.classList.remove('hidden');
      triggerScanBeam();

      // Hide pipeline notice (will be replaced by charts)
      const pipelineNotice = document.querySelector('.pipeline-notice');
      if (pipelineNotice) {
        pipelineNotice.classList.add('hidden');
      }

      // Trigger AI analysis
      analyzeWithAPI(file);
    };

    previewImage.onerror = () => {
      showError('Could not decode that image. Try another photo of your plant.');
    };

    previewImage.src = currentObjectUrl;
  }

  // Click & keyboard activation
  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
    fileInput.value = '';
  });

  // Drag & drop
  ['dragenter', 'dragover'].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add('drag-over');
    });
  });

  ['dragleave', 'drop'].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove('drag-over');
    });
  });

  dropzone.addEventListener('drop', (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });

  // Clipboard paste (Ctrl+V anywhere on page)
  window.addEventListener('paste', (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (file) {
          handleFile(file);
          break;
        }
      }
    }
  });

  // Preview controls
  toggleGridBtn.addEventListener('click', () => {
    const isHidden = microGrid.classList.toggle('hidden');
    toggleGridBtn.classList.toggle('active', !isHidden);
  });

  rescanBtn.addEventListener('click', triggerScanBeam);
  replaceBtn.addEventListener('click', () => fileInput.click());

  clearBtn.addEventListener('click', () => {
    if (currentObjectUrl) {
      URL.revokeObjectURL(currentObjectUrl);
      currentObjectUrl = null;
    }
    previewImage.removeAttribute('src');
    microGrid.classList.add('hidden');
    toggleGridBtn.classList.remove('active');
    previewStage.classList.add('hidden');
    dropzone.classList.remove('hidden');
    clearError();

    // Hide results section
    const resultsSection = document.getElementById('results-section');
    resultsSection.classList.add('hidden');

    // Destroy charts
    if (window.confidenceChartInstance) {
      window.confidenceChartInstance.destroy();
      window.confidenceChartInstance = null;
    }
    if (window.severityChartInstance) {
      window.severityChartInstance.destroy();
      window.severityChartInstance = null;
    }
    if (window.riskChartInstance) {
      window.riskChartInstance.destroy();
      window.riskChartInstance = null;
    }

    // Show pipeline notice again
    const pipelineNotice = document.querySelector('.pipeline-notice');
    if (pipelineNotice) {
      pipelineNotice.classList.remove('hidden');
    }
  });
})();
