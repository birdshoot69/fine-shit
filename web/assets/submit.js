import { toast } from "https://ui-sdk.dev/web@0/toast.js";
import { api } from "./api.js";
import { escapeHtml, formatBytes } from "./ui.js";

const form = document.getElementById("submission-form");
const status = document.getElementById("form-status");
const weightsInput = document.getElementById("weights");
const sourceControl = document.getElementById("source-kind");
const weightControl = document.getElementById("weight-kind");
const hfFields = document.getElementById("hf-fields");
const uploadFields = document.getElementById("upload-fields");
const hfLink = document.getElementById("hf-link");
const promptInput = document.getElementById("system-prompt");
const promptCount = document.getElementById("prompt-count");
const pendingCount = document.getElementById("pending-count");
const liveLogCard = document.getElementById("live-log-card");
const liveLogStage = document.getElementById("live-log-stage");
const liveLogLines = document.getElementById("live-log-lines");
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

function sourceKind() {
  return sourceControl.value || "hf";
}

function weightKind() {
  return weightControl.value || "complete";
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
      weightKind() === "lora"
        ? 'LoRA needs <span class="mono">adapter_config.json</span> and <span class="mono">adapter_model*.safetensors</span>.'
        : 'Complete weights need <span class="mono">config.json</span>, <span class="mono">tokenizer_config.json</span>, <span class="mono">tokenizer.json</span> and <span class="mono">*.safetensors</span>.';
  } else {
    help.innerHTML = `${files.length} file${files.length === 1 ? "" : "s"} selected · ${formatBytes(total)} to upload.`;
  }
}

function updateVisibility() {
  const source = sourceKind();
  hfFields.hidden = source !== "hf";
  uploadFields.hidden = source !== "upload";
  renderFileSummary();
}

function parseHfLink(raw) {
  const value = clean(raw);
  if (!value) throw new Error("Paste a Hugging Face link.");

  let match = value.match(
    /^https?:\/\/huggingface\.co\/([^/\s]+)\/([^/\s]+)(?:\/tree\/([0-9a-fA-F]{7,40}))?\/?$/,
  );
  if (match) {
    if (!match[3]) {
      throw new Error("The Hugging Face link must include a commit SHA, for example /tree/<commit>.");
    }
    return { repo: `${match[1]}/${match[2]}`, revision: match[3].toLowerCase() };
  }

  match = value.match(/^([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)@([0-9a-fA-F]{7,40})$/);
  if (match) {
    return { repo: `${match[1]}/${match[2]}`, revision: match[3].toLowerCase() };
  }

  throw new Error("Use a pinned Hugging Face link or owner/model@commit.");
}

function getValues() {
  const source = sourceKind();
  const weights = weightKind();
  const parsed = source === "hf" ? parseHfLink(hfLink.value) : null;
  return {
    displayName: clean(document.getElementById("display-name").value),
    technique: clean(document.getElementById("technique").value),
    source,
    weights,
    hfLink: clean(hfLink.value),
    submissionType:
      source === "hf"
        ? weights === "lora"
          ? "lora_adapter"
          : "merged_hf"
        : weights === "lora"
          ? "lora_adapter"
          : "local_weights",
    modelSource: source === "hf" ? parsed?.repo || "" : weights === "lora" ? "adapter" : "weights",
    revision: source === "hf" ? parsed?.revision || "" : "",
    systemPrompt: clean(promptInput.value),
    notes: clean(document.getElementById("notes").value),
  };
}

function validate(values, files) {
  const errors = [];
  if (!values.displayName) errors.push("Display name is required.");
  if (!values.technique) errors.push("Technique is required.");

  if (values.source === "hf") {
    try {
      parseHfLink(values.hfLink);
    } catch (error) {
      errors.push(error.message);
    }
  } else {
    const names = files.map((file) => file.name.toLowerCase());
    if (values.weights === "lora") {
      if (!names.includes("adapter_config.json")) {
        errors.push("LoRA uploads need adapter_config.json.");
      }
      if (!names.some((name) => /^adapter_model.*\.safetensors$/.test(name))) {
        errors.push("LoRA uploads need adapter_model*.safetensors.");
      }
    } else {
      if (!names.includes("config.json")) errors.push("Complete weights need config.json.");
      if (!names.some((name) => name.endsWith(".safetensors"))) {
        errors.push("Complete weights need at least one *.safetensors file.");
      }
      if (!names.includes("tokenizer_config.json")) {
        errors.push("Complete weights need tokenizer_config.json so vLLM can serve them.");
      }
      if (!names.includes("tokenizer.json")) {
        errors.push("Complete weights need tokenizer.json so vLLM can serve them.");
      }
    }
  }

  for (const file of files) {
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".safetensors") && !lower.endsWith(".json") && !lower.endsWith(".txt")) {
      errors.push(`"${file.name}" is not a safetensors, JSON or text file.`);
    }
  }

  if (values.systemPrompt.length > 512) errors.push("System prompt must be 512 characters or fewer.");
  return errors;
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

async function refreshLiveLog(teamId) {
  try {
    const data = await api.get(
      `/api/submissions/${encodeURIComponent(teamId)}/log?lines=160`,
    );
    liveLogCard.hidden = false;
    liveLogStage.textContent = data.stage || "Waiting";
    const nearBottom =
      liveLogLines.scrollHeight - liveLogLines.scrollTop - liveLogLines.clientHeight < 30;
    liveLogLines.textContent = (data.lines || []).join("\n") || "No log output yet.";
    if (nearBottom) liveLogLines.scrollTop = liveLogLines.scrollHeight;
  } catch (error) {
    liveLogCard.hidden = false;
    liveLogStage.textContent = "Could not load the run log";
    liveLogLines.textContent = String(error.message || error);
  }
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
        setStatus("info", `Validating <span class="mono">${escapeHtml(teamId)}</span>…`);
      } else if (state === "VALIDATED") {
        setStatus("info", `Validation passed for <span class="mono">${escapeHtml(teamId)}</span>. Starting the Colab pipeline…`);
      } else if (state === "PENDING" || state === "QUEUED") {
        setStatus("info", `Queued for Colab evaluation: <span class="mono">${escapeHtml(teamId)}</span>.`);
      } else if (state === "RUNNING") {
        setStatus("info", `The Colab pipeline is running for <span class="mono">${escapeHtml(teamId)}</span>. This can take a while.`);
      } else if (state === "SUCCESS") {
        const score = result?.scoring?.composite_score;
        setStatus("ok", `Evaluation complete for <span class="mono">${escapeHtml(teamId)}</span>${score == null ? "" : `: composite ${escapeHtml(String(score))}`}. <a href="leaderboard.html">Open the leaderboard</a>.`);
        toast.success("Evaluation complete", { description: `${teamId} is on the leaderboard.` });
        stopPolling();
      } else if (state === "FAILED_VALIDATION") {
        setStatus("error", `Validation failed for <span class="mono">${escapeHtml(teamId)}</span>: ${escapeHtml(submission?.detail || "see results")}.`);
        toast.error("Validation failed", { description: submission?.detail || "Open the leaderboard for details." });
        stopPolling();
      } else if (state === "ERROR" || state === "RUNTIME_ERROR" || state === "SERVER_STARTUP_ERROR" || state === "EVAL_TIMEOUT") {
        setStatus("error", `Evaluation failed for <span class="mono">${escapeHtml(teamId)}</span>: ${escapeHtml(submission?.detail || "see results")}.`);
        toast.error("Evaluation failed", { description: submission?.detail || "Open the leaderboard for details." });
        stopPolling();
      } else {
        setStatus("info", `Status: ${escapeHtml(state)}. <a href="leaderboard.html">Open the leaderboard</a>.`);
      }
      await refreshLiveLog(teamId);
      refreshCounts();
    } catch (error) {
      stopPolling();
      setStatus("error", escapeHtml(error.message || String(error)));
    }
  };
  poll();
  pollTimer = window.setInterval(poll, 2500);
}

weightsInput.addEventListener("valuechange", () => {
  selectedFiles = weightsInput.value ?? [];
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

sourceControl.addEventListener("valuechange", () => window.setTimeout(updateVisibility, 0));
weightControl.addEventListener("valuechange", () => window.setTimeout(updateVisibility, 0));
promptInput.addEventListener("input", () => {
  promptCount.textContent = String(promptInput.value.length);
});

form.querySelector('button[type="reset"]')?.addEventListener("click", () => {
  stopPolling();
  status.className = "form-status";
  status.textContent = "";
  liveLogCard.hidden = true;
  liveLogLines.textContent = "";
});

form.addEventListener("reset", () => {
  selectedFiles = [];
  window.setTimeout(() => {
    weightsInput.value = [];
    promptCount.textContent = "0";
    updateVisibility();
  }, 0);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  setStatus("info", "Uploading the submission and starting validation…");

  let values;
  try {
    values = getValues();
  } catch (error) {
    setStatus("error", escapeHtml(error.message || String(error)));
    toast.error("Check the Hugging Face link", { description: error.message || String(error) });
    return;
  }
  const files = values.source === "upload" ? fileList() : [];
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

updateVisibility();
refreshCounts();
