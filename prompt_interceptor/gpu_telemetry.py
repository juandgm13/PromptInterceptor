"""
GPU readings for the dashboard: load, temperature, power and VRAM, with a minute of history.

A daemon thread samples every SAMPLE_INTERVAL_S seconds:
- backend "ollama": ``nvidia-smi --query-gpu`` (installed with every NVIDIA driver; no pip package). Without
  nvidia-smi, or after MAX_FAILURES failed reads in a row, the sampler gives up and reports available=False.
- backend "strata": the Strata server's ``GET /metrics`` (``hardware``), which reads NVIDIA, AMD and Apple GPUs.
- backend "ollama" on another computer (``target`` is not this PC): nothing is read. nvidia-smi would show this
  PC's GPU, not the one running the model, and Ollama's API reports no GPU temperature or load; /api/gpu says
  ``remote: true`` so the dashboard can say why there is no reading.

Anything that cannot be read is None; nothing here can stop the proxy.
"""

from __future__ import annotations

import collections
import functools
import ipaddress
import os
import socket
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import httpx

from .config import get_config, is_strata, strata_auth_headers

SAMPLE_INTERVAL_S = 2.0
HISTORY = 30                      # 30 samples x 2 s = one minute
MAX_FAILURES = 3

NVIDIA_SMI_QUERY = "index,name,utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total"


def _float(text: Any) -> Optional[float]:
    """A number from nvidia-smi's CSV ("[N/A]", "N/A", "" -> None)."""
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


def parse_nvidia_smi(output: str) -> List[Dict[str, Any]]:
    """Rows of ``nvidia-smi --query-gpu=NVIDIA_SMI_QUERY --format=csv,noheader,nounits`` as reading dicts.

    Memory is reported in MiB and returned in bytes, like Strata's /metrics.
    """
    gpus = []
    for line in output.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        mib = 1024 * 1024
        used, total = _float(parts[5]), _float(parts[6])
        gpus.append({
            "index": int(_float(parts[0]) or 0),
            "name": parts[1] or None,
            "util": _float(parts[2]),
            "temp": _float(parts[3]),
            "power": _float(parts[4]),
            "mem_used": int(used * mib) if used is not None else None,
            "mem_total": int(total * mib) if total is not None else None,
        })
    return gpus


def _num(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def parse_strata_metrics(data: Any) -> List[Dict[str, Any]]:
    """GPU readings from a Strata ``GET /metrics`` body (serve/telemetry.py's sample()).

    ``hardware`` carries one GPU's readings as flat ``gpu_*`` keys (gpu_util, gpu_temp, gpu_power, gpu_mem_used,
    gpu_mem_total; with several cards these are the sum/average/max) and, with several cards, a ``gpus`` list with
    each card's own (util, temp, power, mem_used, mem_total, name). ``hardware_static`` has gpu_name.
    """
    if not isinstance(data, dict):
        return []
    hw = data.get("hardware") if isinstance(data.get("hardware"), dict) else {}
    static = data.get("hardware_static") if isinstance(data.get("hardware_static"), dict) else {}
    if isinstance(hw.get("gpus"), list) and hw["gpus"]:
        rows = [r for r in hw["gpus"] if isinstance(r, dict)]
    else:
        rows = [{"index": 0, "name": static.get("gpu_name"),
                 **{k: hw.get(f"gpu_{k}") for k in ("util", "temp", "power", "mem_used", "mem_total")}}]
    gpus = []
    for i, row in enumerate(rows):
        idx = row.get("index")
        reading = {
            "index": int(idx) if isinstance(idx, (int, float)) and not isinstance(idx, bool) else i,
            "name": row.get("name") or static.get("gpu_name"),
            "util": _num(row.get("util")),
            "temp": _num(row.get("temp")),
            "power": _num(row.get("power")),
            "mem_used": int(row["mem_used"]) if _num(row.get("mem_used")) is not None else None,
            "mem_total": int(row["mem_total"]) if _num(row.get("mem_total")) is not None else None,
        }
        if any(reading[k] is not None for k in ("util", "temp", "power", "mem_used")):
            gpus.append(reading)
    return gpus


def target_host(target: str) -> str:
    """The host name or address of a target URL ("http://192.168.1.20:11434" -> "192.168.1.20")."""
    try:
        return (urlsplit(target if "://" in target else f"http://{target}").hostname or "").lower()
    except ValueError:
        return ""


@functools.lru_cache(maxsize=32)
def is_local_host(host: str) -> bool:
    """True when ``host`` is this computer: localhost, a loopback or unspecified address, this PC's name, or a
    name/address that resolves to one of this PC's addresses. Unknown names count as remote (no false readings).
    Cached: a target does not move while the proxy runs."""
    if not host or host == "localhost" or host.endswith(".localhost"):
        return True
    own_names = {socket.gethostname().lower(), socket.getfqdn().lower()}
    if host in own_names:
        return True
    try:
        addrs = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except (OSError, UnicodeError):
        return False
    own = set()
    for name in own_names:
        try:
            own |= {info[4][0] for info in socket.getaddrinfo(name, None)}
        except (OSError, UnicodeError):
            pass
    for addr in addrs:
        try:
            ip = ipaddress.ip_address(addr.split("%")[0])
        except ValueError:
            continue
        if ip.is_loopback or ip.is_unspecified or addr in own:
            return True
    return False


def _read_nvidia_smi(exe: str) -> List[Dict[str, Any]]:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    out = subprocess.run(
        [exe, f"--query-gpu={NVIDIA_SMI_QUERY}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=2, creationflags=flags,
    )
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or f"nvidia-smi exited {out.returncode}")
    return parse_nvidia_smi(out.stdout)


def _read_strata(target: str, headers: Dict[str, str]) -> List[Dict[str, Any]]:
    with httpx.Client(timeout=2.0) as client:
        r = client.get(f"{target}/metrics", headers=headers)
        r.raise_for_status()
        return parse_strata_metrics(r.json())


class GpuSampler:
    """Samples the GPUs in a background thread and keeps the last HISTORY readings of each."""

    def __init__(self, config: Optional[Any] = None):
        self._config = config                                # None: the live config (the backend can change)
        self._lock = threading.Lock()
        self._gpus: Dict[int, Dict[str, Any]] = {}          # index -> latest reading
        self._history: Dict[int, collections.deque] = {}
        self._failures = 0
        self._smi_gave_up = False
        self._smi: Optional[str] = None
        self._smi_looked = False
        self._last_source: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    @property
    def config(self) -> Any:
        return self._config or get_config()

    @property
    def source(self) -> str:
        """"strata", "nvidia-smi" (Ollama on this PC) or "remote" (Ollama on another computer: no readings)."""
        if is_strata(self.config):
            return "strata"
        return "nvidia-smi" if is_local_host(target_host(self.config.target)) else "remote"

    # --------------------------------------------------------------------------------------- sampling
    def read(self, source: str) -> List[Dict[str, Any]]:
        if source == "strata":
            return _read_strata(self.config.target, strata_auth_headers(self.config))
        if source == "remote":
            return []
        if not self._smi_looked:
            self._smi, self._smi_looked = shutil.which("nvidia-smi"), True
            self._smi_gave_up = self._smi is None
        if self._smi_gave_up:
            return []
        return _read_nvidia_smi(self._smi)

    def sample_once(self) -> None:
        source = self.source
        if source != self._last_source:                 # backend changed: start the history afresh
            with self._lock:
                self._gpus, self._history, self._failures = {}, {}, 0
            self._last_source = source
        try:
            gpus = self.read(source)
        except Exception:
            gpus = []
        now = time.time()
        with self._lock:
            if not gpus:
                self._failures += 1
                # Strata may simply not be up yet: keep trying; a missing/broken nvidia-smi will not fix itself
                if source == "nvidia-smi" and self._failures >= MAX_FAILURES and not self._history:
                    self._smi_gave_up = True
                self._gpus = {}
                return
            self._failures = 0
            self._gpus = {g["index"]: g for g in gpus}
            for g in gpus:
                hist = self._history.setdefault(g["index"], collections.deque(maxlen=HISTORY))
                hist.append({"t": now, "util": g.get("util"), "temp": g.get("temp")})

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(SAMPLE_INTERVAL_S)

    def start(self) -> "GpuSampler":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="gpu-telemetry", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    # --------------------------------------------------------------------------------------- views
    @property
    def available(self) -> bool:
        with self._lock:
            return bool(self._gpus)

    def latest(self) -> Optional[Dict[str, Any]]:
        """The current reading of every GPU, compact, for a log entry; None when there is none."""
        with self._lock:
            if not self._gpus:
                return None
            return {"gpus": [{k: g.get(k) for k in ("index", "name", "util", "temp", "power", "mem_used",
                                                     "mem_total")} for g in self._gpus.values()]}

    def view(self) -> Dict[str, Any]:
        """GET /api/gpu: availability, the source, and each GPU's reading with its minute of history."""
        source = self.source
        with self._lock:
            if source == "remote":
                return {"available": False, "remote": True, "source": source,
                        "target_host": target_host(self.config.target), "interval_s": SAMPLE_INTERVAL_S,
                        "gpus": []}
            gpus = []
            for index, g in sorted(self._gpus.items()):
                hist = list(self._history.get(index, ()))
                gpus.append({**g, "history": {"util": [h["util"] for h in hist],
                                              "temp": [h["temp"] for h in hist]}})
            return {"available": bool(gpus), "remote": False, "source": source,
                    "interval_s": SAMPLE_INTERVAL_S, "gpus": gpus}


_sampler: Optional[GpuSampler] = None
_sampler_lock = threading.Lock()


def get_sampler(start: bool = True) -> Optional[GpuSampler]:
    """The process-wide sampler, created (and started) on first use; None when start=False and none exists."""
    global _sampler
    with _sampler_lock:
        if _sampler is None and start:
            _sampler = GpuSampler().start()
        return _sampler


def latest_snapshot() -> Optional[Dict[str, Any]]:
    """The running sampler's current reading, or None (no sampler started, or no GPU readable)."""
    sampler = _sampler
    return sampler.latest() if sampler is not None else None


def reset_sampler() -> None:
    """Stop and forget the process-wide sampler (tests, and a backend change)."""
    global _sampler
    with _sampler_lock:
        if _sampler is not None:
            _sampler.stop()
        _sampler = None
