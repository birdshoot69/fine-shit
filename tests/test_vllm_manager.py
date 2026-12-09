"""Phase 3 gate: a real child process is launched and killed on exit and on exception."""

from __future__ import annotations

import os
import socket
import sys
import time

import pytest

from hackathon_eval.config import VLLMSettings
from hackathon_eval.vllm_manager import (
    ServerStartupError,
    TeardownError,
    VLLMServer,
    VramMonitor,
    build_serve_command,
    extra_serve_args,
    gpu_info,
    hardware_matches_baseline,
    hardware_payload,
    port_is_open,
    read_gpu_memory_used_mb,
)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def settings(port: int, **overrides) -> VLLMSettings:
    payload = {
        "host": "127.0.0.1",
        "port": port,
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.85,
        "dtype": "float16",
        "startup_timeout_sec": 30,
        "request_timeout_sec": 30,
        "enable_reasoning_parser": False,
    }
    payload.update(overrides)
    return VLLMSettings.model_validate(payload)


def mock_command(port: int, *extra: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "hackathon_eval.mockserver",
        "--port",
        str(port),
        "--model",
        "team_alpha",
        *extra,
    ]


def process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_serve_command_for_a_merged_checkpoint():
    command = build_serve_command(
        model_ref="/models/team_alpha",
        team_id="team_alpha",
        vllm=settings(8000, max_model_len=8192, gpu_memory_utilization=0.85, dtype="bfloat16"),
    )
    assert os.path.basename(command[0]) == "vllm"
    assert command[1:] == [
        "serve",
        "/models/team_alpha",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--served-model-name",
        "team_alpha",
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.85",
        "--dtype",
        "bfloat16",
    ]


def test_serve_command_for_a_lora_adapter():
    command = build_serve_command(
        model_ref="Qwen/Qwen3-0.6B",
        team_id="team_alpha",
        vllm=settings(8000, max_model_len=8192, gpu_memory_utilization=0.85, dtype="bfloat16"),
        adapter_ref="/models/adapter",
    )
    assert os.path.basename(command[0]) == "vllm"
    assert command[1:] == [
        "serve",
        "Qwen/Qwen3-0.6B",
        "--enable-lora",
        "--lora-modules",
        "team_alpha=/models/adapter",
        "--max-lora-rank",
        "128",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.85",
        "--dtype",
        "bfloat16",
    ]


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_dtype_flows_from_config_into_the_serve_command(dtype):
    command = build_serve_command(
        model_ref="weights", team_id="team_alpha", vllm=settings(8000, dtype=dtype)
    )
    assert command[command.index("--dtype") + 1] == dtype
    assert command[command.index("--max-model-len") + 1] == "8192"
    assert command[command.index("--gpu-memory-utilization") + 1] == "0.85"


def test_extra_serve_args_come_from_the_environment():
    assert extra_serve_args({}) == []
    assert extra_serve_args({"HACKATHON_EVAL_VLLM_EXTRA_ARGS": ""}) == []
    assert extra_serve_args(
        {"HACKATHON_EVAL_VLLM_EXTRA_ARGS": "--enforce-eager --swap-space 2"}
    ) == [
        "--enforce-eager",
        "--swap-space",
        "2",
    ]


def test_context_manager_terminates_the_process_on_normal_exit(tmp_path):
    port = free_port()
    server = VLLMServer(
        vllm=settings(port),
        team_id="team_alpha",
        log_path=tmp_path / "vllm.log",
        command=mock_command(port),
        poll_interval_sec=0.05,
        teardown_grace_sec=2.0,
    )
    with server:
        pid = server.pid
        assert pid is not None
        assert process_exists(pid)
        assert port_is_open("127.0.0.1", port)
        assert server.peak_vram_mb is None or isinstance(server.peak_vram_mb, int)
    assert not port_is_open("127.0.0.1", port)
    assert not process_exists(pid)
    assert "mock: serving" in (tmp_path / "vllm.log").read_text()


def test_peak_vram_survives_teardown(tmp_path, monkeypatch):
    """The recorded peak must outlive stop(); result writers read it after the with block."""
    import hackathon_eval.vllm_manager as manager

    monkeypatch.setattr(manager, "read_gpu_memory_used_mb", lambda: 1234)
    port = free_port()
    server = VLLMServer(
        vllm=settings(port),
        team_id="team_alpha",
        log_path=tmp_path / "vllm.log",
        command=mock_command(port),
        poll_interval_sec=0.05,
        teardown_grace_sec=1.0,
    )
    with server:
        time.sleep(0.1)
        assert server.peak_vram_mb == 1234
    assert server.peak_vram_mb == 1234


def test_context_manager_terminates_the_process_on_exception(tmp_path):
    port = free_port()
    server = VLLMServer(
        vllm=settings(port),
        team_id="team_alpha",
        log_path=tmp_path / "vllm.log",
        command=mock_command(port),
        poll_interval_sec=0.05,
        teardown_grace_sec=2.0,
    )
    with pytest.raises(RuntimeError, match="boom inside the with block"):
        with server:
            pid = server.pid
            raise RuntimeError("boom inside the with block")
    assert not port_is_open("127.0.0.1", port)
    assert not process_exists(pid)


def test_a_child_that_ignores_sigterm_is_sigkilled(tmp_path):
    port = free_port()
    grace = 0.5
    server = VLLMServer(
        vllm=settings(port),
        team_id="team_alpha",
        log_path=tmp_path / "vllm.log",
        command=mock_command(port, "--ignore-sigterm", "--spawn-port-holder"),
        poll_interval_sec=0.05,
        teardown_grace_sec=grace,
        port_close_timeout_sec=15.0,
    )
    with server:
        pid = server.pid
        assert port_is_open("127.0.0.1", port)
    assert not port_is_open("127.0.0.1", port)
    assert not process_exists(pid)
    assert "spawned port holder" in (tmp_path / "vllm.log").read_text()


def test_a_child_that_ignores_sigterm_needs_the_full_grace_period(tmp_path):
    port = free_port()
    server = VLLMServer(
        vllm=settings(port),
        team_id="team_alpha",
        log_path=tmp_path / "vllm.log",
        command=mock_command(port, "--ignore-sigterm"),
        poll_interval_sec=0.05,
        teardown_grace_sec=0.4,
        port_close_timeout_sec=15.0,
    )
    with server:
        started = time.monotonic()
    assert time.monotonic() - started >= 0.35
    assert not port_is_open("127.0.0.1", port)


def test_startup_timeout_is_reported_and_the_process_is_cleaned_up(tmp_path):
    port = free_port()
    server = VLLMServer(
        vllm=settings(port, startup_timeout_sec=1),
        team_id="team_alpha",
        log_path=tmp_path / "vllm.log",
        command=[sys.executable, "-c", "import time; time.sleep(30)"],
        poll_interval_sec=0.05,
        teardown_grace_sec=0.5,
    )
    with pytest.raises(ServerStartupError):
        with server:
            pass
    assert not port_is_open("127.0.0.1", port)


def test_log_tail_reports_the_last_lines(tmp_path):
    port = free_port()
    server = VLLMServer(
        vllm=settings(port),
        team_id="team_alpha",
        log_path=tmp_path / "vllm.log",
        command=mock_command(port),
        poll_interval_sec=0.05,
        teardown_grace_sec=1.0,
    )
    with server:
        pass
    assert "mock: serving" in server.log_tail(5)


def test_vram_monitor_degrades_to_none_without_a_gpu():
    monitor = VramMonitor(interval_sec=0.01, reader=lambda: None)
    monitor.start()
    time.sleep(0.05)
    assert monitor.stop() is None
    assert monitor.samples == 0


def test_vram_monitor_keeps_the_peak():
    values = iter([10, 50, 20] * 100)
    monitor = VramMonitor(interval_sec=0.01, reader=lambda: next(values))
    monitor.start()
    time.sleep(0.1)
    assert monitor.stop() == 50


def test_read_gpu_memory_degrades_to_none(monkeypatch):
    import hackathon_eval.vllm_manager as manager

    monkeypatch.setattr(manager, "_load_pynvml", lambda: None)
    monkeypatch.setattr(manager, "_run_nvidia_smi", lambda arguments: None)
    assert read_gpu_memory_used_mb() is None


def test_gpu_info_uses_pynvml_when_it_is_present(monkeypatch):
    import hackathon_eval.vllm_manager as manager

    class FakeMemory:
        total = 16 * 1024 * 1024 * 1024
        used = 2 * 1024 * 1024 * 1024

    class FakePynvml:
        def nvmlInit(self):
            return None

        def nvmlShutdown(self):
            return None

        def nvmlDeviceGetHandleByIndex(self, index):
            return index

        def nvmlDeviceGetName(self, handle):
            return b"Tesla T4"

        def nvmlDeviceGetMemoryInfo(self, handle):
            return FakeMemory()

        def nvmlSystemGetDriverVersion(self):
            return b"550.54.15"

        def nvmlDeviceGetCudaComputeCapability(self, handle):
            return 7, 5

    monkeypatch.setattr(manager, "_load_pynvml", lambda: FakePynvml())
    info = gpu_info()
    assert info is not None
    assert info.name == "Tesla T4"
    assert info.memory_mb == 16384
    assert info.compute_capability == "7.5"
    assert read_gpu_memory_used_mb() == 2048


def test_hardware_payload_reports_nulls_without_a_gpu(monkeypatch):
    import hackathon_eval.vllm_manager as manager

    monkeypatch.setattr(manager, "_load_pynvml", lambda: None)
    monkeypatch.setattr(manager, "_run_nvidia_smi", lambda arguments: None)
    payload = hardware_payload()
    assert payload["gpu_name"] is None
    assert "boot_id" in payload


def test_hardware_matches_baseline():
    same = {"gpu_name": "Tesla T4", "boot_id": "a"}
    assert hardware_matches_baseline(same, {"gpu_name": "Tesla T4", "boot_id": "a"})[0] is True
    assert hardware_matches_baseline(same, {"gpu_name": "NVIDIA A100", "boot_id": "a"})[0] is False
    assert hardware_matches_baseline(same, {"gpu_name": "Tesla T4", "boot_id": "b"})[0] is False
    assert hardware_matches_baseline({}, {"gpu_name": "Tesla T4"})[0] is False
    assert hardware_matches_baseline({"gpu_name": "Tesla T4"}, {"gpu_name": "Tesla T4"})[0] is True


def test_teardown_error_type_exists():
    assert issubclass(TeardownError, RuntimeError)
