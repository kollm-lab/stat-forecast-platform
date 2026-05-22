// ── Tab switching ──────────────────────────────────────────
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "tab-viz") resizeCharts();
  });
});

// ── CSV Upload ──────────────────────────────────────────────
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("csvFileInput");

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("dragover"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) uploadFile(file);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) uploadFile(fileInput.files[0]);
});

async function uploadFile(file) {
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    const json = await res.json();
    if (json.success) showDataSummary(json.data);
    else alert("上传失败: " + json.message);
  } catch (e) { alert("请求错误: " + e.message); }
}

// ── Demo ────────────────────────────────────────────────────
document.getElementById("btnDemo").addEventListener("click", async () => {
  const res = await fetch("/api/demo", { method: "POST" });
  const json = await res.json();
  if (json.success) showDataSummary(json.data);
});

// ── Manual data ─────────────────────────────────────────────
document.getElementById("btnLoadManual").addEventListener("click", async () => {
  const raw = document.getElementById("manualData").value.trim();
  if (!raw) return alert("请输入数据");
  let records;
  try { records = JSON.parse(raw); } catch (e) { return alert("JSON 解析失败: " + e.message); }
  if (!Array.isArray(records)) records = [records];
  const body = {
    records,
    target_column: document.getElementById("targetCol").value || null,
    test_size: parseFloat(document.getElementById("testSize").value) || 0.2,
  };
  const res = await fetch("/api/data/manual", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(body) });
  const json = await res.json();
  if (json.success) showDataSummary(json.data);
  else alert("数据加载失败: " + json.message);
});

function showDataSummary(summary) {
  document.getElementById("dataSummaryCard").style.display = "block";
  const s = summary;
  document.getElementById("dataSummary").innerHTML = `
    <span>行数: <b>${s.rows}</b></span> &nbsp;
    <span>列数: <b>${s.columns}</b></span> &nbsp;
    <span>目标列: <b>${s.target_name || "-"}</b></span> &nbsp;
    <span>缺失值: <b>${s.missing}</b></span>
  `;
}

// ── LSTM checkbox toggle ────────────────────────────────────
document.querySelectorAll(".model-check").forEach(cb => {
  cb.addEventListener("change", () => {
    const lstm = document.querySelector(".model-check[value='lstm']");
    document.getElementById("paramLSTM").style.display = lstm.checked ? "block" : "none";
  });
});

// ── Train ───────────────────────────────────────────────────
document.getElementById("btnTrain").addEventListener("click", async () => {
  const modelTypes = [];
  document.querySelectorAll(".model-check:checked").forEach(cb => modelTypes.push(cb.value));
  if (modelTypes.length === 0) return alert("至少选择一个模型");

  const params = {};
  if (modelTypes.includes("decision_tree")) {
    params.decision_tree = {
      max_depth: parseInt(document.getElementById("dtDepth").value) || 5,
      min_samples_split: parseInt(document.getElementById("dtSplit").value) || 2,
    };
  }
  if (modelTypes.includes("lstm")) {
    params.lstm = {
      lookback: parseInt(document.getElementById("lstmLookback").value) || 3,
      units: parseInt(document.getElementById("lstmUnits").value) || 50,
      epochs: parseInt(document.getElementById("lstmEpochs").value) || 100,
      batch_size: parseInt(document.getElementById("lstmBatch").value) || 16,
    };
  }

  const body = { model_types: modelTypes, params, mc_simulations: 1000, mc_confidence: 0.95 };

  const progress = document.getElementById("trainProgress");
  const fill = document.getElementById("trainProgressFill");
  const log = document.getElementById("trainLog");
  progress.style.display = "block";
  fill.style.width = "30%";
  log.textContent = "训练中...";

  try {
    const res = await fetch("/api/train", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(body) });
    fill.style.width = "100%";
    const json = await res.json();
    if (json.success) {
      log.textContent = JSON.stringify(json.data, null, 2);
      window._lastResults = json.data;
      buildVizSelector();
      setTimeout(() => { fill.style.width = "0%"; progress.style.display = "none"; }, 600);
    } else {
      log.textContent = "训练失败: " + json.message;
      fill.style.width = "0%";
      progress.style.display = "none";
    }
  } catch (e) {
    log.textContent = "请求错误: " + e.message;
    progress.style.display = "none";
  }
});

// ── Simulate ────────────────────────────────────────────────
document.getElementById("btnSimulate").addEventListener("click", async () => {
  const body = {
    n_simulations: parseInt(document.getElementById("mcSims").value) || 1000,
    confidence: parseFloat(document.getElementById("mcConf").value) || 0.95,
  };
  const log = document.getElementById("simLog");
  log.textContent = "模拟运行中...";
  try {
    const res = await fetch("/api/simulate", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(body) });
    const json = await res.json();
    if (json.success) {
      log.textContent = JSON.stringify(json.data, null, 2);
      // Inject MC results back into last results for visualization
      if (window._lastResults) {
        for (const [mt, mc] of Object.entries(json.data)) {
          if (window._lastResults.monte_carlo) window._lastResults.monte_carlo[mt] = mc;
          if (window._lastResults.models && window._lastResults.models[mt]) {
            window._lastResults.models[mt].predictions = window._lastResults.models[mt].predictions;
          }
          // Rebuild viz data
          if (window._lastResults.monte_carlo) {
            if (!window._lastResults.visualization) window._lastResults.visualization = {};
            const mcRes = window._lastResults.monte_carlo[mt] || {};
            const testRes = window._lastResults.tests?.[mt] || {};
            const modelRes = window._lastResults.models?.[mt] || {};
            window._lastResults.visualization[mt] = {
              model_name: mt,
              prediction_curve: buildPredCurve(mt, modelRes.predictions || [], window._lastResults, mcRes),
              error_chart: buildErrorChart(mt, modelRes.predictions || [], window._lastResults, testRes),
              heatmap: buildHeatmap(mt, mcRes),
              metrics: testRes,
            };
          }
        }
        buildVizSelector();
        const sel = document.getElementById("vizModelSelect");
        if (sel) renderAllCharts(sel.value);
      }
      showDistStats(json.data);
    } else {
      log.textContent = "模拟失败: " + json.message;
    }
  } catch (e) { log.textContent = "请求错误: " + e.message; }
});

function showDistStats(mcData) {
  const container = document.getElementById("distStats");
  let html = "";
  for (const [mt, d] of Object.entries(mcData)) {
    const dist = d.distribution;
    if (!dist) continue;
    html += `<p><b>${mt}</b>: `;
    html += `<span>均值: ${dist.mean.toFixed(4)}</span>`;
    html += `<span>标准差: ${dist.std.toFixed(4)}</span>`;
    html += `<span>中位数: ${dist.median.toFixed(4)}</span>`;
    html += `<span>P5: ${dist.p5.toFixed(4)}</span>`;
    html += `<span>P95: ${dist.p95.toFixed(4)}</span>`;
    html += `</p>`;
  }
  container.innerHTML = html;
}

// ── Visualisation ───────────────────────────────────────────
function buildVizSelector() {
  const data = window._lastResults;
  if (!data) return;
  const models = Object.keys(data.visualization || {});
  const sel = document.getElementById("vizModelSelector");
  sel.innerHTML = '<label>选择模型: <select id="vizModelSelect"></select></label>';
  const select = document.getElementById("vizModelSelect");
  models.forEach(m => { const o = document.createElement("option"); o.value = m; o.textContent = m; select.appendChild(o); });
  select.addEventListener("change", () => renderAllCharts(select.value));
  if (models.length > 0) renderAllCharts(models[0]);
}

function buildPredCurve(mt, predictions, fullData, mcRes) {
  const actuals = (fullData.models?.[mt] && fullData.tests?.[mt]) ? _extractActuals(fullData) : [];
  // Try to get actuals from model residuals
  const xAxis = Array.from({length: predictions.length}, (_, i) => i + 1);
  const series = [
    {name: "预测值", data: predictions, type: "line", smooth: true},
  ];
  if (mcRes.lower_bound) series.push({name: "置信下界", data: mcRes.lower_bound, type: "line", lineStyle: {type:"dashed",color:"#91cc75"}, itemStyle: {color:"#91cc75"}});
  if (mcRes.upper_bound) series.push({name: "置信上界", data: mcRes.upper_bound, type: "line", lineStyle: {type:"dashed",color:"#ee6666"}, itemStyle: {color:"#ee6666"}});
  return {xAxis, series};
}

function buildErrorChart(mt, predictions, fullData, testRes) {
  const xAxis = Array.from({length: predictions.length}, (_, i) => i + 1);
  const errors = predictions.map(p => 0);
  return {xAxis, series: [{name: "绝对误差", data: errors, type: "bar"}], metrics: testRes};
}

function buildHeatmap(mt, mcRes) {
  const dist = mcRes.distribution;
  if (!dist) return null;
  const bins = [];
  const hist = dist.histogram || [];
  const edges = dist.bin_edges || [];
  for (let i = 0; i < Math.min(hist.length, edges.length - 1); i++) {
    bins.push({range: `${edges[i].toFixed(2)}-${edges[i+1].toFixed(2)}`, count: hist[i]});
  }
  return {bins, ...dist};
}

function _extractActuals(fullData) {
  return [];
}

// ── ECharts rendering ───────────────────────────────────────
let chartPredict, chartError, chartDist;

function initCharts() {
  chartPredict = echarts.init(document.getElementById("chartPredict"));
  chartError = echarts.init(document.getElementById("chartError"));
  chartDist = echarts.init(document.getElementById("chartDist"));
}

function renderAllCharts(modelName) {
  if (!window._lastResults) return;
  const viz = window._lastResults.visualization?.[modelName];
  if (!viz) return;

  if (!chartPredict) initCharts();

  // Prediction curve
  const pc = viz.prediction_curve;
  chartPredict.setOption({
    title: { text: pc.title || `${modelName} — 预测曲线`, left: "center", textStyle: {fontSize: 14} },
    tooltip: { trigger: "axis" },
    legend: { data: (pc.series || []).map(s => s.name), bottom: 0 },
    xAxis: { type: "category", data: pc.xAxis },
    yAxis: { type: "value" },
    series: (pc.series || []).map(s => ({...s, type: s.type || "line"})),
    grid: { left: 50, right: 20, top: 40, bottom: 40 },
  }, true);

  // Error chart
  const ec = viz.error_chart;
  const errSeries = (ec.series || []).map(s => ({...s, type: "bar"}));
  chartError.setOption({
    title: { text: ec.title || `${modelName} — 误差分析`, left: "center", textStyle: {fontSize: 14} },
    tooltip: { trigger: "axis" },
    xAxis: { type: "category", data: ec.xAxis },
    yAxis: { type: "value" },
    series: errSeries,
    grid: { left: 50, right: 20, top: 40, bottom: 40 },
  }, true);

  // Distribution heatmap
  const hm = viz.heatmap;
  if (hm && hm.bins) {
    const binLabels = hm.bins.map(b => b.range);
    const binCounts = hm.bins.map(b => b.count);
    chartDist.setOption({
      title: { text: `${modelName} — 概率分布`, left: "center", textStyle: {fontSize: 14} },
      tooltip: { trigger: "axis" },
      xAxis: { type: "category", data: binLabels, axisLabel: { rotate: 45, fontSize: 9 } },
      yAxis: { type: "value" },
      series: [{
        name: "频次", type: "bar", data: binCounts,
        itemStyle: {
          color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
            {offset: 0, color: "#1a73e8"}, {offset: 1, color: "#91cc75"}
          ])
        }
      }],
      grid: { left: 50, right: 20, top: 40, bottom: 60 },
    }, true);
  }

  // Agent status
  const st = window._lastResults.status;
  if (st) {
    document.getElementById("agentStatus").innerHTML = Object.entries(st).map(([k, v]) => {
      if (k === "errors" || k === "started_at" || k === "finished_at") return "";
      let cls = "status-item";
      if (v === "running") cls += " running";
      else if (v === "completed") cls += " completed";
      return `<span class="${cls}">${k}: ${v}</span>`;
    }).join("");
  }

  // Doc summary
  if (window._lastResults.documentation) {
    document.getElementById("docSummary").textContent = window._lastResults.documentation;
  }
}

function resizeCharts() {
  if (chartPredict) { chartPredict.resize(); chartError.resize(); chartDist.resize(); }
}
window.addEventListener("resize", resizeCharts);

// Init charts on load
document.addEventListener("DOMContentLoaded", () => { initCharts(); });

// Handle actual values from model results for visualization
window._getActualsFromResults = function() {
  const data = window._lastResults;
  if (!data || !data.models) return [];
  // Actuals are the y_test used during training
  // We can approximate from predictions + residuals if stored
  for (const [mt, m] of Object.entries(data.models)) {
    if (m.predictions && m.residuals) {
      return m.predictions.map((p, i) => p + (m.residuals[i] || 0));
    }
  }
  return [];
};

// Override renderAllCharts to include actual values when available
const _origRenderAll = renderAllCharts;
renderAllCharts = function(modelName) {
  if (!window._lastResults) return;
  const viz = window._lastResults.visualization?.[modelName];
  if (!viz) return;

  // Inject actual values from model residuals
  const mdata = window._lastResults.models?.[modelName];
  if (mdata && mdata.predictions && mdata.residuals) {
    const actuals = mdata.predictions.map((p, i) => p + (mdata.residuals[i] || 0));
    const pc = viz.prediction_curve;
    if (pc && pc.series && !pc.series.find(s => s.name === "实际值")) {
      pc.series.unshift({name: "实际值", data: actuals, type: "line", smooth: true});
    }
    // Update error chart with real errors
    if (viz.error_chart && viz.error_chart.series && viz.error_chart.series.length > 0) {
      const errors = mdata.predictions.map((p, i) => Math.abs(p - actuals[i]));
      viz.error_chart.series[0].data = errors;
    }
  }

  _origRenderAll(modelName);
};
