import { toast } from "https://ui-sdk.dev/web@0/toast.js";
import { api } from "./api.js";
import { escapeHtml, formatBytes } from "./ui.js";

const form = document.getElementById("submission-form");
const status = document.getElementById("form-status");
const weightsInput = document.getElementById("weights");
const typeSelect = document.getElementById("submission-type");
const revisionInput = document.getElementById("revision");
const revisionHelp = document.getElementById("revision-help");
const promptInput = document.getElementById("system-prompt");
const promptCount = document.getElementById("prompt-count");
const pendingCount = document.getElementById("pending-count");
const submitButton = form.querySelector('button[type="submit"]');

let selectedFiles = [];
let pollTimer = null;

function setStatus(kind, message) {
  status.className = `form-status ${kind}`;
  status.setAttribute("role", kind === "error" ? "alert" : "status");
  status.innerHTML = message;
  if (kind === "error") {
    status.tabIndex = -1;
    status.scrollIntoView({ behavior: "smooth", block: "nearest" });
    status.focus({ preventScroll: true });
  }
}

function clean(value) {
  return String(value ?? "").trim();
}

function isHubSource(type, source, revision = "") {
  if (type === "merged_hf") return true;
  if (type !== "lora_adapter") return false;
  return Boolean(revision.trim());
}

function fileList() {
  const value = weightsInput?.value;
  return Array.isArray(value) ? value : selectedFiles;
}

function renderFileSummary() {
  const files = fileList();
  selectedFiles = files;
  const total = files.reduce((sum, file) => sum + (file.size || 0), 0);
  const help = document.getElementById("weights-help");
  if (!help) return;
  if (files.length === 0) {
    help.innerHTML =
      'Local weights need <span class="mono">config.json</span> and <span class="mono">*.safetensors</span>. A local LoRA needs <span class="mono">adapter_config.json</span> and <span class="mono">adapter_model*.safetensors</span>. Hub submissions need no files here.';
  } else {
    help.innerHTML = `${files.length} file${files.length === 1 ? "" : "s"} selected · ${formatBytes(total)} to upload.`;
  }
}

function currentType() {
  return typeSelect.value || "merged_hf";
}

function updateTypeHelp() {
  const type = currentType();
  if (type === "merged_hf") {
    revisionInput.placeholder = "a1b2c3d4e5f6";
    revisionHelp.innerHTML =
      'Required for a Hub repo: 7–40 lowercase hex characters, never <span class="mono">main</span>.';
  } else if (type === "lora_adapter") {
    revisionInput.placeholder = "a1b2c3d4e5f6 (Hub) or blank (local)";
    revisionHelp.innerHTML =
      'Required when the adapter is a Hub repo. Leave blank for a local path inside <span class="mono">submissions/&lt;team&gt;/</span>.';
  } else {
    revisionInput.placeholder = "";
    revisionHelp.innerHTML =
      'Local checkpoints use <span class="mono">null</span>. Files upload under your model source path.';
  }
}

function validate(values, files) {
  const errors = [];
  if (!/^[a-z0-9_]+$/.test(values.teamId)) {
    errors.push("Submission directory must use lowercase letters, digits, and underscores only.");
  }
  if (!values.displayName) errors.push("Display name is required.");
  if (!values.technique) errors.push("Technique is required.");
  if (!values.modelSource) errors.push("Model source is required.");

  const names = files.map((file) => file.name.toLowerCase());
  const localSource = !isHubSource(values.submissionType, values.modelSource, values.revision);

  if (values.submissionType === "local_weights") {
    if (values.revision) errors.push("Local weights use revision: null. Clear the revision field.");
    if (!names.includes("config.json")) errors.push("Local weights need a config.json file.");
    if (!names.some((name) => name.endsWith(".safetensors"))) {
      errors.push("Local weights need at least one *.safetensors file.");
    }
  }

  if (values.submissionType === "lora_adapter" && localSource) {
    if (values.revision) errors.push("A local LoRA adapter uses revision: null. Clear the revision field.");
    if (!names.includes("adapter_config.json")) {
      errors.push("A local LoRA adapter needs adapter_config.json.");
    }
    if (!names.some((name) => /^adapter_model.*\.safetensors$/.test(name))) {
      errors.push("A local LoRA adapter needs adapter_model*.safetensors.");
    }
  }

  if (isHubSource(values.submissionType, values.modelSource, values.revision)) {
    if (!/^[0-9a-f]{7,40}$/.test(values.revision)) {
      errors.push("A Hub model needs a pinned revision: 7–40 lowercase hex characters.");
    }
  } else if (values.revision && !/^[0-9a-f]{7,40}$/.test(values.revision)) {
    errors.push("Revision must be 7–40 lowercase hex characters, or blank for a local path.");
  }

  for (const file of files) {
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".safetensors") && !lower.endsWith(".json")) {
      errors.push(`"${file.name}" is not a safetensors or JSON file.`);
    }
  }

  if (values.systemPrompt.length > 512) errors.push("System prompt must be 512 characters or fewer.");
  return errors;
}

function getValues() {
  return {
    teamId: clean(document.getElementById("team-id").value),
    displayName: clean(document.getElementById("display-name").value),
    technique: clean(document.getElementById("technique").value),
    submissionType: currentType(),
    modelSource: clean(document.getElementById("model-source").value),
    revision: clean(revisionInput.value).toLowerCase(),
    systemPrompt: clean(promptInput.value),
    notes: clean(document.getElementById("notes").value),
  };
}

function yamlValue(value) {
  return value ? JSON.stringify(value) : "null";
}

function buildManifestYaml() {
  const values = getValues();
  return [
    `display_name: ${yamlValue(values.displayName)}`,
    `technique: ${yamlValue(values.technique)}`,
    `submission_type: ${yamlValue(values.submissionType)}`,
    `model_source: ${yamlValue(values.modelSource)}`,
    `revision: ${yamlValue(values.revision)}`,
    `system_prompt: ${yamlValue(values.systemPrompt)}`,
    `notes: ${yamlValue(values.notes)}`,
  ].join("\n") + "\n";
}

function updateManifestPreview() {
  const preview = document.getElementById("manifest-preview");
  if (preview) preview.textContent = buildManifestYaml();
}

async function refreshCounts() {
  try {
    const data = await api.get("/api/leaderboard");
    pendingCount.textContent = `${data.counts.pending} pending · ${data.counts.scored} scored`;
  } catch {
    pendingCount.textContent = "Backend unavailable";
  }
}

function stopPolling() {
  if (pollTimer) window.clearInterval(pollTimer);
  pollTimer = null;
}

function startPolling(teamId) {
  stopPolling();
  const poll = async () => {
    try {
      const data = await api.get(`/api/submissions/${encodeURIComponent(teamId)}`);
      const submission = data.submission;
      const result = data.result;
      const state = submission?.status || "PENDING";
      if (state === "CHECKING") {
        setStatus("info", `Checking <span class="mono">${escapeHtml(teamId)}</span> with the harness…`);
      } else if (state === "VALIDATED") {
        setStatus("ok", `Validation passed for <span class="mono">${escapeHtml(teamId)}</span>. The submission is ready for evaluation. <a href="leaderboard.html">Open the leaderboard</a>.`);
        toast.success("Validation passed", { description: `${teamId} is ready for evaluation.` });
        stopPolling();
      } else if (state === "FAILED_VALIDATION" || state === "ERROR") {
        setStatus("error", `Validation failed for <span class="mono">${escapeHtml(teamId)}</span>: ${escapeHtml(submission?.detail || "see results")}.`);
        toast.error("Validation failed", { description: submission?.detail || "Open the leaderboard for details." });
        stopPolling();
      } else if (state === "RUNNING") {
        setStatus("info", `Evaluation is running for <span class="mono">${escapeHtml(teamId)}</span>. This can take a while.`);
      } else if (state === "SUCCESS") {
        const score = result?.scoring?.composite_score;
        setStatus("ok", `Evaluation complete for <span class="mono">${escapeHtml(teamId)}</span>${score == null ? "" : `: composite ${escapeHtml(String(score))}`}. <a href="leaderboard.html">Open the leaderboard</a>.`);
        toast.success("Evaluation complete", { description: `${teamId} is on the leaderboard.` });
        stopPolling();
      } else if (state === "PENDING") {
        setStatus("info", `Queued: <span class="mono">${escapeHtml(teamId)}</span>.`);
      } else {
        setStatus("info", `Status: ${escapeHtml(state)}. <a href="leaderboard.html">Open the leaderboard</a>.`);
      }
      refreshCounts();
    } catch (error) {
      stopPolling();
      setStatus("error", escapeHtml(error.message || String(error)));
    }
  };
  poll();
  pollTimer = window.setInterval(poll, 2500);
}

weightsInput.addEventListener("valuechange", (event) => {
  selectedFiles = event.detail?.value ?? weightsInput.value ?? [];
  renderFileSummary();
});

const fileListElement = weightsInput.querySelector("ui-file-input-list");
if (fileListElement) {
  new MutationObserver(() => window.setTimeout(renderFileSummary, 0)).observe(fileListElement, {
    childList: true,
  });
}

weightsInput.addEventListener("reject", (event) => {
  const rejected = event.detail?.value ?? [];
  const messages = rejected.map((entry) => {
    const name = entry.file?.name ?? entry.name ?? "file";
    const reasons = entry.reasons ?? entry.reason ?? [];
    return `${name}: ${Array.isArray(reasons) ? reasons.join(", ") : reasons}`;
  });
  setStatus("error", `Some files were rejected. ${escapeHtml(messages.join("; "))}`);
});

typeSelect.addEventListener("valuechange", () =>
  window.setTimeout(() => {
    updateTypeHelp();
    updateManifestPreview();
  }, 0),
);
promptInput.addEventListener("input", () => {
  promptCount.textContent = String(promptInput.value.length);
});

form.addEventListener("input", updateManifestPreview);

form.querySelector('button[type="reset"]')?.addEventListener("click", () => {
  stopPolling();
  status.className = "form-status";
  status.textContent = "";
});

form.addEventListener("reset", () => {
  selectedFiles = [];
  window.setTimeout(() => {
    weightsInput.value = [];
    renderFileSummary();
    promptCount.textContent = "0";
    updateTypeHelp();
    updateManifestPreview();
  }, 0);
});

document.getElementById("copy-manifest").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(buildManifestYaml());
    toast.success("submission.yaml copied");
  } catch {
    toast.error("Could not copy", { description: "Select the preview text and copy it manually." });
  }
});

document.getElementById("download-manifest").addEventListener("click", () => {
  const blob = new Blob([buildManifestYaml()], { type: "text/yaml" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "submission.yaml";
  link.click();
  URL.revokeObjectURL(url);
  toast.success("submission.yaml downloaded");
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  setStatus("info", "Uploading the submission and starting validation…");

  const values = getValues();
  const files = fileList();
  const errors = validate(values, files);
  if (errors.length > 0) {
    setStatus(
      "error",
      `<strong>Fix ${errors.length} issue${errors.length === 1 ? "" : "s"}:</strong><ul style="margin:6px 0 0 18px;padding:0">${errors
        .map((error) => `<li>${escapeHtml(error)}</li>`)
        .join("")}</ul>`,
    );
    toast.error("Submission not sent", {
      description: `${errors.length} field${errors.length === 1 ? "" : "s"} need attention.`,
    });
    return;
  }

  const payload = new FormData();
  payload.append("team_id", values.teamId);
  payload.append("display_name", values.displayName);
  payload.append("technique", values.technique);
  payload.append("submission_type", values.submissionType);
  payload.append("model_source", values.modelSource);
  payload.append("revision", values.revision);
  payload.append("system_prompt", values.systemPrompt);
  payload.append("notes", values.notes);
  for (const file of files) payload.append("weights", file, file.name);

  submitButton.disabled = true;
  try {
    const result = await api.postForm("/api/submissions", payload);
    setStatus("info", `Submitted <span class="mono">${escapeHtml(result.team_id)}</span>. Validation is running…`);
    toast.success("Submission accepted", { description: `${result.team_id} is being validated.` });
    form.reset();
    await refreshCounts();
    startPolling(result.team_id);
  } catch (error) {
    setStatus("error", escapeHtml(error.message || String(error)));
    toast.error("Submission failed", { description: error.message || String(error) });
  } finally {
    submitButton.disabled = false;
  }
});

updateTypeHelp();
renderFileSummary();
updateManifestPreview();
refreshCounts();
