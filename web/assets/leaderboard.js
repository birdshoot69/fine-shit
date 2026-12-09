import { api } from "./api.js";
import { escapeHtml, formatBytes, formatDate, formatNumber, formatPct, formatSigned } from "./ui.js";

const body = document.getElementById("leaderboard-body");
const queueBody = document.getElementById("queue-body");
const search = document.getElementById("search");
const techniqueFilter = document.getElementById("technique-filter");
const tableCount = document.getElementById("table-count");
const dataNote = document.getElementById("data-note");
const overlay = document.getElementById("run-log-overlay");
const tabs = [...document.querySelectorAll(".detail-tab")];

let scoredRows = [];
let selectedTechnique = "__all__";
let pollTimer = null;
let runLogTimer = null;
let detailTeam = null;
let lastFocused = null;
const submissionsById = new Map();
const resultsById = new Map();

const TYPE_LABELS = {
  merged_hf: "Hub · merged",
  local_weights: "Local · merged",
  lora_adapter: "LoRA",
};

function normalize(payload) {
  const metrics = payload.metrics || {};
  const scoring = payload.scoring || {};
  return {
    ...payload,
    display_name: payload.display_name || payload.team_id || "unknown",
    technique: payload.technique || "unknown",
    composite: Number(scoring.composite_score ?? 0),
    livebench: Number(metrics.livebench_avg ?? 0),
    delta: Number(scoring.livebench_delta ?? 0),
    format: Number(metrics.format_compliance_rate ?? 0),
    retention: Number(metrics.retention_accuracy ?? 0),
    tps: Number(metrics.median_tps ?? 0),
    efficiency: scoring.efficiency == null ? null : Number(scoring.efficiency),
    categories: metrics.livebench_categories || {},
    livebenchSamples: metrics.livebench_samples || {},
    scopes: metrics.livebench_scopes || {},
    retentionScope: metrics.retention_scope || null,
    sanitySamples: metrics.sanity_samples,
    p95: metrics.p95_latency_sec,
    meanTokens: metrics.mean_completion_tokens,
    peak: metrics.peak_vram_mb,
    holdout: metrics.holdout_accuracy,
    dtype: payload.dtype,
    fingerprint: payload.fingerprint,
    baselineMetrics: scoring.baseline || {},
    flags: Array.isArray(payload.flags) ? payload.flags : [],
  };
}

function metricPanel(row) {
  const categories =
    Object.entries(row.categories)
      .map(([category, score]) => `${category}: ${formatNumber(score, 4)}`)
      .join(" · ") || "n/a";
  const samples =
    Object.entries(row.livebenchSamples)
      .map(([category, count]) => `${category}: ${count}`)
      .join(" · ") || "n/a";
  const scopes =
    Object.entries(row.scopes)
      .map(([category, scope]) => `${category}: ${scope}`)
      .join(" · ") || "n/a";
  const holdout =
    row.holdout == null ? "" : `<span>Holdout accuracy</span><span>${formatPct(row.holdout)}</span>`;
  const pair = (label, value, mono = false) =>
    `<span>${label}</span><span class="${mono ? "mono " : ""}metric-value">${value}</span>`;
  const group = (title, cells) =>
    `<div class="metric-group"><div class="metric-group-title">${title}</div><div class="metric-grid">${cells}</div></div>`;
  return `<div class="metric-panel" role="region" aria-label="All metrics for ${escapeHtml(row.display_name)}">
    ${group("LiveBench", [
      pair("Average", formatNumber(row.livebench, 4)),
      pair("Categories", escapeHtml(categories)),
      pair("Items", escapeHtml(samples)),
      pair("Scopes", escapeHtml(scopes)),
      holdout,
    ].join(""))}
    ${group("Throughput &amp; memory", [
      pair("Median TPS", formatNumber(row.tps, 1)),
      pair("p95 latency", row.p95 == null ? "n/a" : `${formatNumber(row.p95, 2)} s`),
      pair("Mean completion tokens", row.meanTokens == null ? "n/a" : formatNumber(row.meanTokens, 1)),
      pair("Peak VRAM", row.peak == null ? "n/a" : `${row.peak} MB`),
    ].join(""))}
    ${group("Compliance", [
      pair("Format", formatPct(row.format)),
      pair("Retention", `${formatPct(row.retention)} (${escapeHtml(row.retentionScope || "unknown")}, ${row.sanitySamples ?? "?"} items)`),
      pair("Dtype", escapeHtml(row.dtype || "unknown")),
    ].join(""))}
    ${group("Baseline comparison", [
      pair("Baseline LiveBench", formatNumber(row.baselineMetrics.livebench_avg, 4)),
      pair("Baseline retention", formatPct(row.baselineMetrics.retention_accuracy)),
      pair("Baseline TPS", formatNumber(row.baselineMetrics.median_tps, 1)),
    ].join(""))}
    ${group("Run identity", pair("Fingerprint", escapeHtml(row.fingerprint || "n/a"), true))}
  </div>`;
}

function errorDetail(payload) {
  const error = payload?.error || {};
  return String(error.summary || error.detail || error.reason || payload?.status || "n/a");
}

function filteredRows() {
  const query = search.value.trim().toLowerCase();
  return scoredRows.filter((row) => {
    if (selectedTechnique !== "__all__" && row.technique !== selectedTechnique) return false;
    if (!query) return true;
    return [row.team_id, row.display_name, row.technique].some((value) =>
      String(value ?? "").toLowerCase().includes(query),
    );
  });
}

function renderScored() {
  const rows = filteredRows();
  tableCount.textContent = `${rows.length} entr${rows.length === 1 ? "y" : "ies"}`;
  if (rows.length === 0) {
    body.innerHTML = '<tr><td colspan="8" class="empty">No scored teams match the current filters.</td></tr>';
    return;
  }
  body.innerHTML = rows
    .map((row) => {
      const id = escapeHtml(row.team_id);
      return `<tr class="link-row" data-team="${id}" tabindex="0">
        <td class="rank num">${row.rank}</td>
        <td class="team"><strong>${escapeHtml(row.display_name)}</strong></td>
        <td class="col-submitted">${escapeHtml(row.submitted ? formatDate(row.submitted) : "—")}</td>
        <td class="num score">${formatNumber(row.composite, 2)}</td>
        <td class="num col-livebench">${formatNumber(row.livebench, 4)}</td>
        <td class="num col-format">${formatPct(row.format)}</td>
        <td class="num col-retention">${formatPct(row.retention)}</td>
        <td class="num col-efficiency">${row.efficiency == null ? "n/a" : formatPct(row.efficiency)}</td>
      </tr>`;
    })
    .join("");
}

function renderQueue(data) {
  const queue = [];
  for (const submission of data.pending || []) {
    queue.push({
      team_id: submission.team_id,
      submission,
      status: submission.status || "PENDING",
      detail: submission.detail || "",
      updated: submission.updated_at || submission.created_at,
    });
  }
  for (const result of data.failed || []) {
    queue.push({
      team_id: result.team_id || "unknown",
      submission: submissionsById.get(result.team_id) || null,
      status: result.status || "ERROR",
      detail: errorDetail(result),
      updated: submissionsById.get(result.team_id)?.updated_at || result.updated_at || "",
    });
  }
  queue.sort((a, b) => String(b.updated).localeCompare(String(a.updated)));
  document.getElementById("stat-queue").textContent = String(queue.length);

  if (queue.length === 0) {
    queueBody.innerHTML = '<tr><td colspan="6" class="empty">Queue is empty.</td></tr>';
    return;
  }

  queueBody.innerHTML = queue
    .map((item) => {
      const submission = item.submission;
      const type = submission ? (TYPE_LABELS[submission.submission_type] || submission.submission_type) : "—";
      const source = submission?.model_source || "—";
      const detail = item.detail || "—";
      const badgeClass = item.status === "SUCCESS" || item.status === "VALIDATED" ? "good" : "pending";
      return `<tr class="link-row" data-team="${escapeHtml(item.team_id)}" tabindex="0">
        <td class="team"><strong>${escapeHtml(submission?.display_name || item.team_id)}</strong><span class="mono">${escapeHtml(item.team_id)}</span></td>
        <td><span class="badge ${badgeClass}">${escapeHtml(item.status)}</span></td>
        <td class="col-type">${escapeHtml(type)}</td>
        <td class="mono col-source">${escapeHtml(source)}</td>
        <td>${escapeHtml(formatDate(item.updated))}</td>
        <td class="col-detail" title="${escapeHtml(detail)}">${escapeHtml(detail.length > 90 ? `${detail.slice(0, 90)}…` : detail)}</td>
      </tr>`;
    })
    .join("");
}

function setTab(name) {
  for (const tab of tabs) {
    const selected = tab.dataset.tab === name;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    const panel = document.getElementById(tab.getAttribute("aria-controls"));
    if (panel) panel.hidden = !selected;
  }
}

function renderInfoPanel() {
  const submission = submissionsById.get(detailTeam) || null;
  const result = resultsById.get(detailTeam) || null;
  const sec = (value) => (value == null ? "n/a" : `${formatNumber(value, 1)} s`);
  const infoRow = (label, value) =>
    value == null || String(value).trim() === ""
      ? ""
      : `<div><dt>${escapeHtml(label)}</dt><dd>${value}</dd></div>`;
  const status = submission?.status || result?.status || null;
  const wall = result?.wall_clock_sec;
  const timing = wall
    ? infoRow("Startup", sec(wall.startup))
      + infoRow("LiveBench", sec(wall.livebench))
      + infoRow("Sanity / MMLU", sec(wall.sanity))
      + infoRow("Holdout", sec(wall.holdout))
      + infoRow("Total", sec(wall.total))
    : infoRow("Total", "n/a");
  const facts =
    infoRow("Team", escapeHtml(detailTeam))
    + infoRow("Technique", submission?.technique ? escapeHtml(submission.technique) : null)
    + infoRow(
        "Type",
        submission ? escapeHtml(TYPE_LABELS[submission.submission_type] || submission.submission_type) : null,
      )
    + infoRow(
        "Model source",
        submission?.model_source || result?.model_ref
          ? escapeHtml(submission?.model_source || result?.model_ref)
          : null,
      )
    + infoRow("Revision", submission?.revision ? `<span class="mono">${escapeHtml(submission.revision)}</span>` : null)
    + infoRow("Submitted", submission?.created_at ? escapeHtml(formatDate(submission.created_at)) : null)
    + infoRow("Last update", submission?.updated_at ? escapeHtml(formatDate(submission.updated_at)) : null)
    + infoRow("Status", status ? escapeHtml(status) : null)
    + infoRow(
        "Detail",
        status && status !== "SUCCESS"
          ? escapeHtml(submission?.detail || errorDetail(result))
          : null,
      )
    + infoRow("Flags", result?.flags?.length ? escapeHtml(result.flags.join(", ")) : null)
    + infoRow("Weights", submission?.weights_bytes ? escapeHtml(formatBytes(submission.weights_bytes)) : null)
    + infoRow(
        "Files",
        submission?.files?.length
          ? `${submission.files.length} file${submission.files.length === 1 ? "" : "s"}`
          : null,
      )
    + infoRow("Dtype", result?.dtype ? escapeHtml(result.dtype) : null)
    + infoRow("Fingerprint", result?.fingerprint ? `<span class="mono">${escapeHtml(result.fingerprint)}</span>` : null)
    + infoRow("Notes", submission?.notes ? escapeHtml(submission.notes) : null);
  const metrics = result ? metricPanel(normalize(result)) : "";
  document.getElementById("detail-panel-info").innerHTML =
    `<h3 class="detail-section-title">Submission</h3><dl class="spec-list">${facts}</dl>`
    + `<h3 class="detail-section-title">Time taken</h3><dl class="spec-list">${timing}</dl>`
    + (metrics ? `<h3 class="detail-section-title">Metrics</h3>${metrics}` : "");
}

function renderPromptsPanel() {
  const submission = submissionsById.get(detailTeam) || null;
  const prompt = String(submission?.system_prompt ?? "").trim();
  document.getElementById("detail-panel-prompts").innerHTML =
    `<h3 class="detail-section-title">System prompt</h3>`
    + `<pre class="detail-prompt">${escapeHtml(prompt || "No system prompt was submitted.")}</pre>`;
}

function setRunLogBadge(status, active) {
  const badge = document.getElementById("run-log-status");
  badge.textContent = status || "UNKNOWN";
  badge.className = active ? "badge pending" : status === "SUCCESS" ? "badge good" : "badge pending";
}

async function refreshRunLog() {
  if (!detailTeam) return;
  try {
    const data = await api.get(
      `/api/submissions/${encodeURIComponent(detailTeam)}/log?lines=200`,
    );
    setRunLogBadge(data.status, data.active);
    document.getElementById("run-log-stage").textContent = data.stage || "Waiting";
    document.getElementById("run-log-updated").textContent = data.updated_at
      ? `Updated ${formatDate(data.updated_at)}`
      : "";
    const pre = document.getElementById("run-log-lines");
    const nearBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
    pre.textContent = (data.lines || []).join("\n") || "No log output yet.";
    if (nearBottom) pre.scrollTop = pre.scrollHeight;
    if (!data.active) stopLogPolling();
  } catch (error) {
    document.getElementById("run-log-stage").textContent = "Could not load the log";
    document.getElementById("run-log-lines").textContent = String(error.message || error);
    stopLogPolling();
  }
}

function startLogPolling() {
  stopLogPolling();
  runLogTimer = window.setInterval(refreshRunLog, 2000);
}

function stopLogPolling() {
  if (runLogTimer) window.clearInterval(runLogTimer);
  runLogTimer = null;
}

function openDetail(teamId) {
  detailTeam = teamId;
  lastFocused = document.activeElement;
  const submission = submissionsById.get(teamId) || null;
  const result = resultsById.get(teamId) || null;
  document.getElementById("detail-title").textContent =
    submission?.display_name || result?.display_name || teamId;
  document.getElementById("detail-subtitle").textContent = teamId;
  renderInfoPanel();
  renderPromptsPanel();
  setTab("info");
  overlay.hidden = false;
  document.body.classList.add("modal-open");
  document.getElementById("detail-close").focus();
  refreshRunLog();
  startLogPolling();
}

function closeDetail() {
  overlay.hidden = true;
  document.body.classList.remove("modal-open");
  stopLogPolling();
  detailTeam = null;
  lastFocused?.focus();
  lastFocused = null;
}

function renderBaseline(data) {
  const baseline = data.baseline;
  if (!baseline) {
    dataNote.textContent = "No baseline measured yet. The next Colab run will produce one.";
    return;
  }
  const metrics = baseline.metrics || {};
  dataNote.innerHTML =
    `Baseline: <span class="mono">${escapeHtml(baseline.base_model || "base model")}</span> — LiveBench ${formatNumber(metrics.livebench_avg, 4)}, retention ${formatPct(metrics.retention_accuracy)}, ${formatNumber(metrics.median_tps, 1)} tok/s. Each submission is scored against the baseline measured in its own Colab run.`;
}

function renderStats(data) {
  document.getElementById("stat-scored").textContent = String((data.scored || []).length);
  document.getElementById("stat-top").textContent =
    scoredRows.length > 0 ? formatNumber(scoredRows[0].composite, 2) : "n/a";
  const bestDelta = scoredRows.reduce((best, row) => (best == null || row.delta > best ? row.delta : best), null);
  document.getElementById("stat-delta").textContent = bestDelta == null ? "n/a" : formatSigned(bestDelta, 4);
}

function populateTechniques(rows) {
  const current = selectedTechnique;
  const techniques = [...new Set(rows.map((row) => row.technique).filter(Boolean))].sort();
  const content = techniqueFilter.querySelector("ui-select-content");
  content.innerHTML =
    '<ui-select-item value="__all__">All techniques</ui-select-item>' +
    techniques
      .map(
        (technique) =>
          `<ui-select-item value="${escapeHtml(technique)}">${escapeHtml(technique)}</ui-select-item>`,
      )
      .join("");
  selectedTechnique = techniques.includes(current) ? current : "__all__";
  techniqueFilter.value = selectedTechnique;
}

function setPolling(active) {
  if (pollTimer) window.clearInterval(pollTimer);
  pollTimer = active ? window.setInterval(load, 5000) : null;
}

async function load() {
  try {
    await customElements.whenDefined("ui-select");
    const data = await api.get("/api/leaderboard");
    submissionsById.clear();
    for (const item of data.submissions || []) submissionsById.set(item.team_id, item);
    resultsById.clear();
    for (const item of [...(data.scored || []), ...(data.failed || [])]) {
      if (item?.team_id) resultsById.set(String(item.team_id), item);
    }
    scoredRows = (data.scored || [])
      .map(normalize)
      .map((row, index) => ({
        ...row,
        rank: index + 1,
        submitted: submissionsById.get(row.team_id)?.created_at || null,
      }));
    populateTechniques(scoredRows);
    renderScored();
    renderStats(data);
    renderQueue(data);
    renderBaseline(data);
    const active = [...(data.pending || []), ...(data.failed || [])].some((item) =>
      ["PENDING", "CHECKING", "VALIDATED", "RUNNING", "QUEUED"].includes(
        String(item.status || ""),
      ),
    );
    setPolling(active);
  } catch (error) {
    console.error(error);
    body.innerHTML = `<tr><td colspan="8" class="empty">Could not load results: ${escapeHtml(error.message)}</td></tr>`;
    queueBody.innerHTML = '<tr><td colspan="6" class="empty">Could not load queue.</td></tr>';
    setPolling(false);
  }
}

function openFromEvent(event) {
  const row = event.target.closest("tr[data-team]");
  if (row) openDetail(row.dataset.team);
}

body.addEventListener("click", openFromEvent);
queueBody.addEventListener("click", openFromEvent);
for (const container of [body, queueBody]) {
  container.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const row = event.target.closest("tr[data-team]");
    if (!row) return;
    event.preventDefault();
    openDetail(row.dataset.team);
  });
}

for (const tab of tabs) {
  tab.addEventListener("click", () => setTab(tab.dataset.tab));
}
document.querySelector(".detail-tabs").addEventListener("keydown", (event) => {
  const current = tabs.findIndex((tab) => tab.getAttribute("aria-selected") === "true");
  let next = null;
  if (event.key === "ArrowRight") next = (current + 1) % tabs.length;
  else if (event.key === "ArrowLeft") next = (current - 1 + tabs.length) % tabs.length;
  else if (event.key === "Home") next = 0;
  else if (event.key === "End") next = tabs.length - 1;
  else return;
  event.preventDefault();
  setTab(tabs[next].dataset.tab);
  tabs[next].focus();
});

document.getElementById("detail-close").addEventListener("click", closeDetail);
overlay.addEventListener("click", (event) => {
  if (event.target === overlay) closeDetail();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !overlay.hidden) closeDetail();
});

search.addEventListener("input", renderScored);
techniqueFilter.addEventListener("valuechange", (event) => {
  selectedTechnique = event.detail?.value || techniqueFilter.value || "__all__";
  renderScored();
});
load();
