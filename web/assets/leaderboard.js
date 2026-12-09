import { toast } from "https://ui-sdk.dev/web@0/toast.js";
import { api } from "./api.js";
import { escapeHtml, formatDate, formatNumber, formatPct, formatSigned } from "./ui.js";

const body = document.getElementById("leaderboard-body");
const queueBody = document.getElementById("queue-body");
const search = document.getElementById("search");
const techniqueFilter = document.getElementById("technique-filter");
const tableCount = document.getElementById("table-count");
const dataNote = document.getElementById("data-note");

let scoredRows = [];
let selectedTechnique = "__all__";
let pollTimer = null;
const expandedTeams = new Set();

const TYPE_LABELS = {
  merged_hf: "Hub · merged",
  local_weights: "Local · merged",
  lora_adapter: "LoRA",
};

function actionButtons(teamId) {
  const id = escapeHtml(teamId);
  return `<div class="row-actions">
    <button type="button" class="text-button" data-action="log" data-team="${id}">Log</button>
    <button type="button" class="text-button" data-action="check" data-team="${id}">Check</button>
    <button type="button" class="text-button" data-action="remove" data-team="${id}">Remove</button>
  </div>`;
}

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

function metricToggle(row) {
  const id = escapeHtml(row.team_id);
  const open = expandedTeams.has(row.team_id);
  return `<button type="button" class="metric-toggle" data-metric-toggle data-team="${id}" aria-expanded="${open}" aria-controls="metrics-${id}">
    <span class="metric-toggle-label">${open ? "Hide metrics" : "All metrics"}</span>
    <span class="chev" aria-hidden="true">▾</span>
  </button>`;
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
    body.innerHTML = '<tr><td colspan="11" class="empty">No scored teams match the current filters.</td></tr>';
    return;
  }
  body.innerHTML = rows
    .map((row) => {
      const flags = row.flags.length ? `<div class="flag">${escapeHtml(row.flags.join(", "))}</div>` : "";
      const id = escapeHtml(row.team_id);
      const open = expandedTeams.has(row.team_id);
      return `<tr>
        <td class="rank num">${row.rank}</td>
        <td class="team"><strong>${escapeHtml(row.display_name)}</strong><span>${escapeHtml(row.team_id)} · ${escapeHtml(row.technique)}</span></td>
        <td class="num score">${formatNumber(row.composite, 2)}</td>
        <td class="num col-livebench">${formatNumber(row.livebench, 4)}</td>
        <td class="num col-delta">${formatSigned(row.delta, 4)}</td>
        <td class="num col-format">${formatPct(row.format)}</td>
        <td class="num col-retention">${formatPct(row.retention)}</td>
        <td class="num col-tps">${formatNumber(row.tps, 1)}</td>
        <td class="num col-vram">${row.peak == null ? "n/a" : row.peak}</td>
        <td><span class="badge good">Scored</span>${flags}${metricToggle(row)}</td>
        <td>${actionButtons(row.team_id)}</td>
      </tr>
      <tr class="metrics-row" id="metrics-${id}"${open ? "" : " hidden"}>
        <td colspan="11">${metricPanel(row)}</td>
      </tr>`;
    })
    .join("");
}

function renderQueue(data) {
  const submissions = new Map((data.submissions || []).map((item) => [item.team_id, item]));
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
    const submission = submissions.get(result.team_id) || null;
    queue.push({
      team_id: result.team_id || "unknown",
      submission,
      status: result.status || "ERROR",
      detail: errorDetail(result),
      updated: submission?.updated_at || result.updated_at || "",
    });
  }
  queue.sort((a, b) => String(b.updated).localeCompare(String(a.updated)));
  document.getElementById("stat-queue").textContent = String(queue.length);

  if (queue.length === 0) {
    queueBody.innerHTML = '<tr><td colspan="7" class="empty">Queue is empty.</td></tr>';
    return;
  }

  queueBody.innerHTML = queue
    .map((item) => {
      const submission = item.submission;
      const type = submission ? (TYPE_LABELS[submission.submission_type] || submission.submission_type) : "—";
      const source = submission?.model_source || "—";
      const detail = item.detail || "—";
      const actions = submission
        ? actionButtons(item.team_id)
        : '<span class="muted small">no submission record</span>';
      const badgeClass = item.status === "SUCCESS" || item.status === "VALIDATED" ? "good" : "pending";
      return `<tr class="queue-row" data-team="${escapeHtml(item.team_id)}" title="Click for the run log">
        <td class="team"><strong>${escapeHtml(submission?.display_name || item.team_id)}</strong><span class="mono">${escapeHtml(item.team_id)}</span></td>
        <td><span class="badge ${badgeClass}">${escapeHtml(item.status)}</span></td>
        <td class="col-type">${escapeHtml(type)}</td>
        <td class="mono col-source">${escapeHtml(source)}</td>
        <td>${escapeHtml(formatDate(item.updated))}</td>
        <td class="col-detail" title="${escapeHtml(detail)}">${escapeHtml(detail.length > 90 ? `${detail.slice(0, 90)}…` : detail)}</td>
        <td>${actions}</td>
      </tr>`;
    })
    .join("");
}

let runLogTeam = null;
let runLogTimer = null;

function setRunLogBadge(status, active) {
  const badge = document.getElementById("run-log-status");
  badge.textContent = status || "UNKNOWN";
  badge.className = active ? "badge pending" : status === "SUCCESS" ? "badge good" : "badge pending";
}

async function refreshRunLog() {
  if (!runLogTeam) return;
  try {
    const data = await api.get(
      `/api/submissions/${encodeURIComponent(runLogTeam)}/log?lines=200`,
    );
    document.getElementById("run-log-title").textContent = `Run log · ${runLogTeam}`;
    document.getElementById("run-log-subtitle").textContent = data.log
      ? `${data.log} · ${data.active ? "refreshing while the run is active" : "final log"}`
      : "No log file yet.";
    setRunLogBadge(data.status, data.active);
    document.getElementById("run-log-stage").textContent = data.stage || "Waiting";
    document.getElementById("run-log-updated").textContent = data.updated_at
      ? `Updated ${formatDate(data.updated_at)}`
      : "";
    const pre = document.getElementById("run-log-lines");
    const nearBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
    pre.textContent = (data.lines || []).join("\n") || "No log output yet.";
    if (nearBottom) pre.scrollTop = pre.scrollHeight;
    if (!data.active) {
      if (runLogTimer) window.clearInterval(runLogTimer);
      runLogTimer = null;
    }
  } catch (error) {
    document.getElementById("run-log-stage").textContent = "Could not load the log";
    document.getElementById("run-log-lines").textContent = String(error.message || error);
    if (runLogTimer) window.clearInterval(runLogTimer);
    runLogTimer = null;
  }
}

function openRunLog(teamId) {
  runLogTeam = teamId;
  document.getElementById("run-log-overlay").hidden = false;
  document.body.classList.add("modal-open");
  document.getElementById("run-log-close").focus();
  refreshRunLog();
  if (runLogTimer) window.clearInterval(runLogTimer);
  runLogTimer = window.setInterval(refreshRunLog, 2000);
}

function closeRunLog() {
  document.getElementById("run-log-overlay").hidden = true;
  document.body.classList.remove("modal-open");
  if (runLogTimer) window.clearInterval(runLogTimer);
  runLogTimer = null;
  runLogTeam = null;
}

function renderStats(data) {
  document.getElementById("stat-scored").textContent = String((data.scored || []).length);
  document.getElementById("stat-top").textContent =
    scoredRows.length > 0 ? formatNumber(scoredRows[0].composite, 2) : "n/a";
  const bestDelta = scoredRows.reduce((best, row) => (best == null || row.delta > best ? row.delta : best), null);
  document.getElementById("stat-delta").textContent = bestDelta == null ? "n/a" : formatSigned(bestDelta, 4);
}

function renderBaseline(data) {
  const baseline = data.baseline;
  if (!baseline) {
    dataNote.innerHTML = 'No <span class="mono">results/baseline.json</span> yet. The next Colab evaluation will measure one.';
    return;
  }
  const metrics = baseline.metrics || {};
  const hardware = baseline.hardware || {};
  const livebenchScopes = metrics.livebench_scopes
    ? Object.values(metrics.livebench_scopes)
    : [];
  const scope = livebenchScopes.includes("holdout") ? "holdout" : "full source";
  const smoke = baseline.smoke_test ? " (smoke test — evaluations run in smoke mode)" : "";
  const categories =
    Object.entries(metrics.livebench_categories || {})
      .map(([category, score]) => `${category}: ${formatNumber(score, 4)}`)
      .join(" · ") || "n/a";
  const samples =
    Object.entries(metrics.livebench_samples || {})
      .map(([category, count]) => `${category}: ${count}`)
      .join(" · ") || "n/a";
  const scopes =
    Object.entries(metrics.livebench_scopes || {})
      .map(([category, value]) => `${category}: ${value}`)
      .join(" · ") || "n/a";
  const total = baseline.wall_clock_sec?.total;
  const details = [
    `categories ${categories}`,
    `items ${samples}`,
    `scopes ${scopes}`,
    `format ${formatPct(metrics.format_compliance_rate)}`,
    `retention ${formatPct(metrics.retention_accuracy)} (${escapeHtml(metrics.retention_scope || "unknown")}, ${metrics.sanity_samples ?? "?"} items)`,
    `p95 ${metrics.p95_latency_sec == null ? "n/a" : `${formatNumber(metrics.p95_latency_sec, 2)} s`}`,
    `mean tokens ${metrics.mean_completion_tokens == null ? "n/a" : formatNumber(metrics.mean_completion_tokens, 1)}`,
    `peak VRAM ${metrics.peak_vram_mb == null ? "n/a" : `${metrics.peak_vram_mb} MB`}`,
    `dtype ${escapeHtml(baseline.dtype || "unknown")}`,
    total == null ? "" : `baseline total ${formatNumber(total, 1)} s`,
  ]
    .filter(Boolean)
    .join(" · ");
  dataNote.innerHTML = `Baseline: <span class="mono">${escapeHtml(baseline.base_model || "base model")}</span> on ${escapeHtml(hardware.gpu_name || "unknown GPU")}, ${escapeHtml(baseline.dtype || "unknown dtype")} — LiveBench ${formatNumber(metrics.livebench_avg, 4)} (${escapeHtml(scope)}), retention ${formatPct(metrics.retention_accuracy)}, ${formatNumber(metrics.median_tps, 1)} tok/s${escapeHtml(smoke)}.` +
    `<br><span class="small muted">${details}</span>` +
    '<br><span class="small muted">Each submission is scored against the baseline measured in its own Colab run; this note shows the latest run.</span>';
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
    scoredRows = (data.scored || [])
      .map(normalize)
      .map((row, index) => ({ ...row, rank: index + 1 }));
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
    body.innerHTML = `<tr><td colspan="11" class="empty">Could not load results: ${escapeHtml(error.message)}</td></tr>`;
    queueBody.innerHTML = '<tr><td colspan="7" class="empty">Could not load queue.</td></tr>';
    setPolling(false);
  }
}

async function handleAction(event) {
  const button = event.target.closest("button[data-action]");
  if (!button) return;
  const teamId = button.dataset.team;
  const action = button.dataset.action;
  if (action === "log") {
    openRunLog(teamId);
    return;
  }
  button.disabled = true;
  try {
    if (action === "remove") {
      if (!window.confirm(`Remove ${teamId} and its uploaded files?`)) return;
      await api.delete(`/api/submissions/${encodeURIComponent(teamId)}`);
      toast.success("Submission removed", { description: teamId });
    } else if (action === "check") {
      const response = await api.post(`/api/submissions/${encodeURIComponent(teamId)}/check`);
      if (response?.status === "BUSY") {
        toast.info("A job is already running", { description: teamId });
      } else {
        toast.info("Validation started", { description: teamId });
      }
    }
    await load();
  } catch (error) {
    console.error(error);
    toast.error("Action failed", { description: error.message || String(error) });
  } finally {
    button.disabled = false;
  }
}

body.addEventListener("click", (event) => {
  const toggle = event.target.closest("button[data-metric-toggle]");
  if (!toggle) return;
  const teamId = toggle.dataset.team;
  const panel = document.getElementById(`metrics-${teamId}`);
  if (!panel) return;
  const open = !panel.hidden;
  panel.hidden = open;
  toggle.setAttribute("aria-expanded", String(!open));
  toggle.querySelector(".metric-toggle-label").textContent = open ? "All metrics" : "Hide metrics";
  if (open) expandedTeams.delete(teamId);
  else expandedTeams.add(teamId);
});
queueBody.addEventListener("click", (event) => {
  if (event.target.closest("button[data-action]")) return;
  const row = event.target.closest("tr[data-team]");
  if (row) openRunLog(row.dataset.team);
});
queueBody.addEventListener("click", handleAction);
body.addEventListener("click", handleAction);

document.getElementById("run-log-close").addEventListener("click", closeRunLog);
document.getElementById("run-log-overlay").addEventListener("click", (event) => {
  if (event.target.id === "run-log-overlay") closeRunLog();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !document.getElementById("run-log-overlay").hidden) {
    closeRunLog();
  }
});

search.addEventListener("input", renderScored);
techniqueFilter.addEventListener("valuechange", (event) => {
  selectedTechnique = event.detail?.value || techniqueFilter.value || "__all__";
  renderScored();
});
load();
