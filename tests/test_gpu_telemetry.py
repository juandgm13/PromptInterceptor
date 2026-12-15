"""Tests for gpu_telemetry.py (nvidia-smi and Strata /metrics readings, the sampler's views)."""

from unittest.mock import patch

import pytest

from prompt_interceptor import gpu_telemetry
from prompt_interceptor.config import Config
from prompt_interceptor.gpu_telemetry import GpuSampler, parse_nvidia_smi, parse_strata_metrics

MIB = 1024 * 1024


@pytest.fixture(autouse=True)
def _no_global_sampler():
    gpu_telemetry.reset_sampler()
    yield
    gpu_telemetry.reset_sampler()


def test_parse_nvidia_smi_rows_and_na():
    out = ("0, NVIDIA GeForce RTX 4090, 98, 71, 280.55, 18000, 24564\n"
           "1, Tesla P40, [N/A], 40, [N/A], 100, 24576\n"
           "garbage\n")
    gpus = parse_nvidia_smi(out)
    assert len(gpus) == 2
    assert gpus[0] == {"index": 0, "name": "NVIDIA GeForce RTX 4090", "util": 98.0, "temp": 71.0,
                       "power": 280.55, "mem_used": 18000 * MIB, "mem_total": 24564 * MIB}
    assert gpus[1]["util"] is None and gpus[1]["power"] is None and gpus[1]["index"] == 1


def test_parse_strata_single_gpu():
    data = {"hardware": {"gpu_util": 55, "gpu_temp": 66, "gpu_power": 120.5, "gpu_mem_used": 10,
                         "gpu_mem_total": 20, "cpu": 3},
            "hardware_static": {"gpu_name": "RTX 3090"}}
    assert parse_strata_metrics(data) == [{"index": 0, "name": "RTX 3090", "util": 55.0, "temp": 66.0,
                                           "power": 120.5, "mem_used": 10, "mem_total": 20}]


def test_parse_strata_several_gpus():
    data = {"hardware": {"gpu_util": 50, "gpus": [
        {"index": 0, "name": "A", "util": 40, "temp": 60, "power": 100, "mem_used": 1, "mem_total": 2},
        {"index": 1, "name": "B", "util": 60, "temp": 70, "power": None, "mem_used": 3, "mem_total": 4}]}}
    gpus = parse_strata_metrics(data)
    assert [g["name"] for g in gpus] == ["A", "B"]
    assert gpus[1]["power"] is None


def test_parse_strata_without_gpu():
    assert parse_strata_metrics({"hardware": {"cpu": 5}}) == []
    assert parse_strata_metrics("nope") == []


def test_sampler_without_nvidia_smi_reports_unavailable():
    s = GpuSampler(Config(backend="ollama"))
    with patch("prompt_interceptor.gpu_telemetry.shutil.which", return_value=None):
        s.sample_once()
    assert s.available is False
    assert s.latest() is None
    assert s.view() == {"available": False, "source": "nvidia-smi", "interval_s": 2.0, "gpus": []}


def test_sampler_gives_up_after_failures():
    s = GpuSampler(Config(backend="ollama"))
    with patch("prompt_interceptor.gpu_telemetry.shutil.which", return_value="/bin/nvidia-smi"), \
         patch("prompt_interceptor.gpu_telemetry._read_nvidia_smi", side_effect=RuntimeError("no driver")) as rd:
        for _ in range(gpu_telemetry.MAX_FAILURES + 2):
            s.sample_once()
    assert rd.call_count == gpu_telemetry.MAX_FAILURES
    assert s.available is False


def test_sampler_history_and_views():
    s = GpuSampler(Config(backend="ollama"))
    reading = [{"index": 0, "name": "RTX", "util": 50.0, "temp": 60.0, "power": 100.0,
                "mem_used": 1, "mem_total": 2}]
    with patch("prompt_interceptor.gpu_telemetry.shutil.which", return_value="/bin/nvidia-smi"), \
         patch("prompt_interceptor.gpu_telemetry._read_nvidia_smi", return_value=reading):
        for _ in range(gpu_telemetry.HISTORY + 5):
            s.sample_once()
    view = s.view()
    assert view["available"] is True
    assert len(view["gpus"][0]["history"]["util"]) == gpu_telemetry.HISTORY
    assert s.latest() == {"gpus": reading}


def test_sampler_strata_source_uses_metrics():
    s = GpuSampler(Config(backend="strata", target="http://127.0.0.1:8081"))
    with patch("prompt_interceptor.gpu_telemetry._read_strata",
               return_value=[{"index": 0, "name": "X", "util": 1.0, "temp": 2.0, "power": None,
                              "mem_used": None, "mem_total": None}]) as rd:
        s.sample_once()
    assert rd.call_args[0][0] == "http://127.0.0.1:8081"
    assert s.view()["source"] == "strata"
    assert s.available


def test_latest_snapshot_without_sampler():
    assert gpu_telemetry.latest_snapshot() is None
