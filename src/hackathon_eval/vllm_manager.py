"""vLLM server orchestration: launch, readiness, VRAM telemetry, guaranteed teardown (§4.2).

``vllm`` is never imported: the server is a subprocess, so this module is importable on a machine
with no GPU, no CUDA and no vLLM. GPU telemetry degrades to ``None`` when neither ``pynvml`` nor
``nvidia-smi`` is available, and never raises.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import VLLMSettings

VLLM_EXTRA_ARGS_ENV = "HACKATHON_EVAL_VLLM_EXTRA_ARGS"
DEFAULT_TEARDOWN_GRACE_SEC = 15.0
DEFAULT_POLL_INTERVAL_SEC = 2.0
DEFAULT_PORT_CLOSE_TIMEOUT_SEC = 10.0
MAX_LORA_RANK = 128


class ServerStartupError(RuntimeError):
    """The server never became ready inside ``startup_timeout_sec``."""


class TeardownError(RuntimeError):
    """The server survived SIGTERM and SIGKILL, or kept its port open after teardown."""


@dataclass(frozen=True)
class GpuInfo:
    name: str | None = None
    memory_mb: int | None = None
    driver_version: str | None = None
    compute_capability: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_name": self.name,
            "gpu_memory_mb": self.memory_mb,
            "driver_version": self.driver_version,
            "compute_capability": self.compute_capability,
        }


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _to_int(value: Any) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _load_pynvml() -> Any:
    try:
        import pynvml
    except Exception:  # noqa: BLE001 - absent on CPU-only machines and in tests
        return None
    return pynvml


def _run_nvidia_smi(arguments: Sequence[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["nvidia-smi", *arguments], capture_output=True, text=True, timeout=10
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    output = completed.stdout.strip()
    return output or None


def _gpu_info_pynvml() -> GpuInfo | None:
    pynvml = _load_pynvml()
    if pynvml is None:
        return None
    try:
        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001 - no driver, no library, no CUDA
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        capability = None
        try:
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            capability = f"{major}.{minor}"
        except Exception:  # noqa: BLE001 - older NVML without compute capability
            capability = None
        return GpuInfo(
            name=_as_text(pynvml.nvmlDeviceGetName(handle)),
            memory_mb=int(memory.total // (1024 * 1024)),
            driver_version=_as_text(pynvml.nvmlSystemGetDriverVersion()),
            compute_capability=capability,
        )
    except Exception:  # noqa: BLE001 - treat any NVML failure as "no telemetry"
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


def _gpu_info_nvidia_smi() -> GpuInfo | None:
    with_capability = _run_nvidia_smi(
        [
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    if with_capability:
        parts = [part.strip() for part in with_capability.splitlines()[0].split(",")]
        if len(parts) == 4:
            return GpuInfo(
                name=parts[0],
                memory_mb=_to_int(parts[1]),
                driver_version=parts[2],
                compute_capability=parts[3],
            )
    basic = _run_nvidia_smi(
        ["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]
    )
    if not basic:
        return None
    parts = [part.strip() for part in basic.splitlines()[0].split(",")]
    if len(parts) < 3:
        return None
    return GpuInfo(name=parts[0], memory_mb=_to_int(parts[1]), driver_version=parts[2])


def gpu_info() -> GpuInfo | None:
    """The first GPU, via NVML then ``nvidia-smi``; ``None`` when no GPU is visible."""
    info = _gpu_info_pynvml()
    return info if info is not None else _gpu_info_nvidia_smi()


def _pynvml_used_mb(pynvml: Any) -> int | None:
    try:
        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).used // (1024 * 1024))
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


def read_gpu_memory_used_mb() -> int | None:
    """Used GPU memory in MiB, or ``None`` when no GPU telemetry source exists."""
    pynvml = _load_pynvml()
    if pynvml is not None:
        used = _pynvml_used_mb(pynvml)
        if used is not None:
            return used
    output = _run_nvidia_smi(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    if not output:
        return None
    return _to_int(output.splitlines()[0])


def boot_id() -> str | None:
    try:
        value = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def hardware_payload() -> dict[str, Any]:
    """What a score has to be traceable to: the exact card and the session it was produced in."""
    info = gpu_info()
    payload = info.to_dict() if info else GpuInfo().to_dict()
    payload["boot_id"] = boot_id()
    return payload


def hardware_matches_baseline(
    baseline: Mapping[str, Any] | None, current: Mapping[str, Any] | None
) -> tuple[bool, str]:
    """Whether the canonical baseline was produced on this GPU in this session (SPEC.md §5)."""
    baseline = dict(baseline or {})
    current = dict(current or {})
    baseline_name = baseline.get("gpu_name")
    current_name = current.get("gpu_name")
    if not baseline_name:
        return False, "the baseline records no GPU name; recompute it on the judging GPU"
    if baseline_name != current_name:
        return False, (
            f"the baseline was computed on {baseline_name!r} but this machine reports "
            f"{current_name!r}; speed is normalized against base-model TPS, so rerun "
            "hackathon-eval baseline on this GPU"
        )
    baseline_boot = baseline.get("boot_id")
    current_boot = current.get("boot_id")
    if baseline_boot and current_boot and baseline_boot != current_boot:
        return False, (
            "the baseline was computed in a different session (boot id differs); recompute it in "
            "this session with hackathon-eval baseline --force"
        )
    return True, "baseline matches this machine"


class VramMonitor:
    """Poll GPU memory in a background thread and keep the peak; silent when there is no GPU."""

    def __init__(
        self, interval_sec: float = 0.5, reader: Callable[[], int | None] | None = None
    ) -> None:
        self.interval_sec = interval_sec
        self._reader = reader or read_gpu_memory_used_mb
        self.peak_vram_mb: int | None = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> VramMonitor:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="vram-monitor", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> int | None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(self.interval_sec * 4, 5.0))
            self._thread = None
        self.sample()
        return self.peak_vram_mb

    def sample(self) -> int | None:
        value = self._reader()
        if value is None:
            return None
        self.samples += 1
        if self.peak_vram_mb is None or value > self.peak_vram_mb:
            self.peak_vram_mb = value
        return value

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval_sec)


def extra_serve_args(environ: Mapping[str, str] | None = None) -> list[str]:
    """Escape hatch for a tighter card, e.g. ``HACKATHON_EVAL_VLLM_EXTRA_ARGS=--enforce-eager``."""
    source = environ if environ is not None else os.environ
    raw = (source.get(VLLM_EXTRA_ARGS_ENV) or "").strip()
    return shlex.split(raw) if raw else []


def tool_command(name: str) -> str:
    """Prefer the console script next to the running interpreter over ``$PATH``."""
    candidate = Path(sys.executable).with_name(name)
    return str(candidate) if candidate.is_file() else name


def build_serve_command(
    *,
    model_ref: str,
    team_id: str,
    vllm: VLLMSettings,
    adapter_ref: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """The ``vllm serve`` argv of SPEC.md §4.2, with every dial taken from the config."""
    command = [tool_command("vllm"), "serve", model_ref]
    if adapter_ref is not None:
        command += [
            "--enable-lora",
            "--lora-modules",
            f"{team_id}={adapter_ref}",
            "--max-lora-rank",
            str(MAX_LORA_RANK),
        ]
    command += ["--host", vllm.host, "--port", str(vllm.port)]
    if adapter_ref is None:
        command += ["--served-model-name", team_id]
    command += [
        "--max-model-len",
        str(vllm.max_model_len),
        "--gpu-memory-utilization",
        f"{vllm.gpu_memory_utilization:g}",
        "--dtype",
        vllm.dtype,
    ]
    command += list(extra_args)
    return command


def port_is_open(host: str, port: int, timeout: float = 0.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@dataclass
class VLLMServer:
    """One ``vllm serve`` process as a context manager (SPEC.md §4.2).

    ``command`` overrides the built argv, which is what lets the test suite and the mock harness
    exercise the real lifecycle — subprocess, probe, teardown — without a GPU.
    """

    vllm: VLLMSettings
    team_id: str
    log_path: Path
    model_ref: str | None = None
    adapter_ref: str | None = None
    command: Sequence[str] | None = None
    env: Mapping[str, str] | None = None
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC
    teardown_grace_sec: float = DEFAULT_TEARDOWN_GRACE_SEC
    port_close_timeout_sec: float = DEFAULT_PORT_CLOSE_TIMEOUT_SEC
    vram_monitor: VramMonitor | None = None
    teardown_error: str | None = field(default=None, init=False)

    _process: subprocess.Popen | None = field(default=None, init=False, repr=False)
    _log_file: Any = field(default=None, init=False, repr=False)
    _monitor: VramMonitor | None = field(default=None, init=False, repr=False)
    _peak_vram_mb: int | None = field(default=None, init=False)

    @property
    def base_url(self) -> str:
        return f"http://{self.vllm.host}:{self.vllm.port}/v1"

    @property
    def health_url(self) -> str:
        return f"http://{self.vllm.host}:{self.vllm.port}/health"

    @property
    def models_url(self) -> str:
        return f"{self.base_url}/models"

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    @property
    def peak_vram_mb(self) -> int | None:
        monitor = self._monitor or self.vram_monitor
        if monitor is not None:
            return monitor.peak_vram_mb
        return self._peak_vram_mb

    def argv(self) -> list[str]:
        if self.command is not None:
            return list(self.command)
        if self.model_ref is None:
            raise ValueError("VLLMServer needs command= or model_ref=")
        return build_serve_command(
            model_ref=self.model_ref,
            team_id=self.team_id,
            vllm=self.vllm,
            adapter_ref=self.adapter_ref,
            extra_args=extra_serve_args(),
        )

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_path.open("ab")
        environment = dict(os.environ)
        if self.env:
            environment.update(self.env)
        self._process = subprocess.Popen(
            self.argv(),
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=environment,
        )

    def wait_ready(self) -> None:
        deadline = time.monotonic() + self.vllm.startup_timeout_sec
        last = "no probe completed"
        while time.monotonic() < deadline:
            if self._process is not None and self._process.poll() is not None:
                raise ServerStartupError(
                    f"vllm exited with code {self._process.returncode} before serving "
                    f"{self.team_id}\n{self.log_tail()}"
                )
            ready, last = self._probe()
            if ready:
                return
            time.sleep(self.poll_interval_sec)
        raise ServerStartupError(
            f"{self.team_id} was not served within {self.vllm.startup_timeout_sec}s "
            f"({last})\n{self.log_tail()}"
        )

    def _probe(self) -> tuple[bool, str]:
        try:
            with urllib.request.urlopen(self.health_url, timeout=2) as response:
                if response.status != 200:
                    return False, f"health {response.status}"
        except urllib.error.HTTPError as exc:
            return False, f"health {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return False, f"health unreachable: {exc}"
        try:
            with urllib.request.urlopen(self.models_url, timeout=2) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return False, f"models unreachable: {exc}"
        served = [item.get("id") for item in payload.get("data", []) if isinstance(item, dict)]
        if self.team_id in served:
            return True, "ready"
        return False, f"{self.team_id} absent from {served}"

    def __enter__(self) -> VLLMServer:
        try:
            self.start()
            self.wait_ready()
        except BaseException:
            self.stop()
            raise
        monitor = self.vram_monitor or VramMonitor()
        monitor.start()
        self._monitor = monitor
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        try:
            self.stop()
        except TeardownError as error:
            self.teardown_error = str(error)
            if exc_type is None:
                raise
        return False

    def stop(self) -> None:
        """SIGTERM the process group, SIGKILL after the grace, then verify the port is closed."""
        monitor = self._monitor
        self._monitor = None
        if monitor is not None:
            self._peak_vram_mb = monitor.stop()
        process = self._process
        self._process = None
        try:
            if process is not None:
                self._terminate(process)
        finally:
            self._close_log()
        self._wait_port_closed()

    def teardown(self) -> None:
        self.stop()

    def _terminate(self, process: subprocess.Popen) -> None:
        pgid = process.pid
        if process.poll() is None:
            self._signal_group(pgid, signal.SIGTERM)
            try:
                process.wait(timeout=self.teardown_grace_sec)
            except subprocess.TimeoutExpired:
                pass
        if process.poll() is None:
            self._signal_group(pgid, signal.SIGKILL)
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired as exc:
                raise TeardownError(f"vllm process group {pgid} survived SIGKILL") from exc
        self._signal_group(pgid, signal.SIGKILL)
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass

    @staticmethod
    def _signal_group(pgid: int, sig: int) -> None:
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def _wait_port_closed(self) -> None:
        deadline = time.monotonic() + self.port_close_timeout_sec
        while time.monotonic() < deadline:
            if not port_is_open(self.vllm.host, self.vllm.port):
                return
            time.sleep(0.05)
        raise TeardownError(
            f"port {self.vllm.port} is still open after teardown; a child survived "
            "the process group"
        )

    def _close_log(self) -> None:
        log_file = self._log_file
        self._log_file = None
        if log_file is not None:
            try:
                log_file.flush()
                log_file.close()
            except OSError:
                pass

    def log_tail(self, max_lines: int = 20) -> str:
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(lines[-max_lines:])
