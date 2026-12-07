"""Collect REAL telemetry from this machine + its network connection (works over Wi-Fi).
Each sample: TCP-connect latency to a host (RTT proxy), failed-probe share (packet-loss proxy),
CPU %, memory %, and network throughput. Not true ICMP loss — a TCP-connect failure rate.

psutil is used when available; otherwise stdlib fallbacks (ctypes on Windows,
/proc on Linux, load average elsewhere) keep live sampling working instead of
crashing with ModuleNotFoundError on environments where psutil is not installed.
"""
from __future__ import annotations
import os, socket, time
import pandas as pd

try:
    import psutil
except ImportError:  # psutil is optional at runtime; fallbacks below cover it
    psutil = None


def probe(host: str, port: int, timeout: float = 1.0):
    t = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            pass
        return (time.perf_counter() - t) * 1000.0, 0
    except OSError:
        return None, 1


class _FallbackSampler:
    """Stdlib stand-ins for psutil.cpu_percent / virtual_memory / net_io_counters."""

    def __init__(self):
        self._last_cpu = None  # (busy, total) FILETIME ticks, Windows only
        self._last_net = None  # (rx+tx bytes, monotonic time)

    # -- memory ------------------------------------------------------------
    def memory_percent(self) -> float:
        try:
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stat = MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(stat)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                    return float(stat.dwMemoryLoad)
            elif os.path.exists("/proc/meminfo"):
                info = {}
                with open("/proc/meminfo") as fh:
                    for line in fh:
                        parts = line.split()
                        if len(parts) >= 2:
                            info[parts[0].rstrip(":")] = float(parts[1])
                if info.get("MemTotal"):
                    return max(0.0, min(100.0, 100.0 * (1.0 - info.get("MemAvailable", 0.0) / info["MemTotal"])))
            elif hasattr(os, "sysconf"):
                total = os.sysconf("SC_PHYS_PAGES")
                avail = os.sysconf("SC_AVPHYS_PAGES")
                if total:
                    return max(0.0, min(100.0, 100.0 * (1.0 - avail / total)))
        except Exception:
            pass
        return 0.0

    # -- cpu ---------------------------------------------------------------
    def cpu_percent(self) -> float:
        try:
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes

                class FILETIME(ctypes.Structure):
                    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

                def _int(ft):
                    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

                idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
                if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
                    return 0.0
                total = _int(kernel) + _int(user)
                busy = total - _int(idle)
                if self._last_cpu is None:
                    self._last_cpu = (busy, total)
                    return 0.0
                last_busy, last_total = self._last_cpu
                self._last_cpu = (busy, total)
                d_total = total - last_total
                if d_total <= 0:
                    return 0.0
                return max(0.0, min(100.0, 100.0 * (busy - last_busy) / d_total))
            if hasattr(os, "getloadavg") and os.cpu_count():
                return max(0.0, min(100.0, 100.0 * os.getloadavg()[0] / os.cpu_count()))
        except Exception:
            pass
        return 0.0

    # -- network throughput --------------------------------------------------
    def _net_bytes_total(self):
        try:
            if os.path.exists("/proc/net/dev"):
                total = 0
                with open("/proc/net/dev") as fh:
                    for line in fh:
                        if ":" not in line:
                            continue
                        rest = line.split(":", 1)[1].split()
                        if len(rest) >= 9:
                            total += int(rest[0]) + int(rest[8])
                return total
        except Exception:
            pass
        return None

    def throughput_kbps(self, now: float) -> float:
        cur = self._net_bytes_total()
        if cur is None:
            return 0.0
        if self._last_net is None:
            self._last_net = (cur, now)
            return 0.0
        last_bytes, last_t = self._last_net
        self._last_net = (cur, now)
        dt = now - last_t
        return max(0.0, (cur - last_bytes) / 1024.0 / dt) if dt > 0 else 0.0


def collect(host="1.1.1.1", port=443, n=60, interval=1.0, probes=3, timeout=1.0, progress=None) -> pd.DataFrame:
    use_psutil = psutil is not None
    fallback = None
    if use_psutil:
        psutil.cpu_percent(None)
        last, t_last = psutil.net_io_counters(), time.time()
    else:
        fallback = _FallbackSampler()
        fallback.cpu_percent()  # prime the delta-based CPU sampler
        last, t_last = None, time.time()
    rows = []
    for i in range(n):
        t_start = time.time()
        res = [probe(host, port, timeout) for _ in range(probes)]
        rtts = [r for r, f in res if r is not None]
        if use_psutil:
            io, now = psutil.net_io_counters(), time.time()
            kbps = (io.bytes_sent + io.bytes_recv - last.bytes_sent - last.bytes_recv) / 1024 / max(now - t_last, 1e-6)
            last, t_last = io, now
            cpu_pct = psutil.cpu_percent(None)
            memory_pct = psutil.virtual_memory().percent
        else:
            kbps = fallback.throughput_kbps(time.time())
            cpu_pct = fallback.cpu_percent()
            memory_pct = fallback.memory_percent()
        rows.append(dict(net_latency_ms=(sum(rtts) / len(rtts)) if rtts else timeout * 1000,
                         probe_loss_pct=100.0 * sum(f for _, f in res) / probes,
                         cpu_pct=cpu_pct, memory_pct=memory_pct, net_kBps=kbps))
        if progress:
            progress((i + 1) / n)
        time.sleep(max(0.0, interval - (time.time() - t_start)))
    return pd.DataFrame(rows)
