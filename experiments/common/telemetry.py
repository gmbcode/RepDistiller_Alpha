"""Lightweight RAM/VRAM telemetry and non-blocking periodic Drive logging."""

import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
import time

import torch

from .artifacts import copy_file


def _process_and_system_ram_gib():
    """Return (process_rss_gib, system_used_gib, system_total_gib) without extra deps."""
    rss_gib = used_gib = total_gib = None
    try:
        if sys.platform.startswith("linux"):
            meminfo = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    meminfo[parts[0].rstrip(":")] = int(parts[1])  # KiB
            if "MemTotal" in meminfo:
                total_gib = meminfo["MemTotal"] / 2**20
                avail = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
                used_gib = (meminfo["MemTotal"] - avail) / 2**20
            for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    rss_gib = int(line.split()[1]) / 2**20
                    break
        elif os.name == "nt":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX(dwLength=ctypes.sizeof(_MEMORYSTATUSEX))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_gib = stat.ullTotalPhys / 2**30
                used_gib = (stat.ullTotalPhys - stat.ullAvailPhys) / 2**30

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS(cb=ctypes.sizeof(_PROCESS_MEMORY_COUNTERS))
            get_proc = ctypes.windll.kernel32.GetCurrentProcess
            get_proc.restype = ctypes.c_void_p
            get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
            get_mem.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            get_mem.restype = ctypes.c_int
            if get_mem(get_proc(), ctypes.byref(counters), counters.cb):
                rss_gib = counters.WorkingSetSize / 2**30
    except Exception:
        pass
    return rss_gib, used_gib, total_gib


def memory_snapshot(device):
    """Collect current process/system RAM and CUDA VRAM metrics in GiB."""
    rss_gib, sys_used_gib, sys_total_gib = _process_and_system_ram_gib()
    snapshot = {
        "ram_rss_gib": round(rss_gib, 3) if rss_gib is not None else None,
        "ram_used_gib": round(sys_used_gib, 3) if sys_used_gib is not None else None,
        "ram_total_gib": round(sys_total_gib, 3) if sys_total_gib is not None else None,
    }
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        snapshot.update({
            "vram_alloc_gib": round(torch.cuda.memory_allocated(device) / 2**30, 3),
            "vram_peak_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
            "vram_reserved_gib": round(torch.cuda.memory_reserved(device) / 2**30, 3),
            "vram_total_gib": round(props.total_memory / 2**30, 3),
        })
    else:
        snapshot.update({
            "vram_alloc_gib": 0.0,
            "vram_peak_gib": 0.0,
            "vram_reserved_gib": 0.0,
            "vram_total_gib": 0.0,
        })
    return snapshot


def format_memory(snapshot):
    parts = []
    if snapshot.get("vram_total_gib"):
        parts.append(
            f"VRAM peak {snapshot['vram_peak_gib']:.2f}/{snapshot['vram_total_gib']:.1f} GiB "
            f"(res {snapshot['vram_reserved_gib']:.2f})"
        )
    if snapshot.get("ram_rss_gib") is not None:
        if snapshot.get("ram_total_gib") is not None:
            parts.append(
                f"RAM proc {snapshot['ram_rss_gib']:.2f} GiB "
                f"(sys {snapshot['ram_used_gib']:.1f}/{snapshot['ram_total_gib']:.1f})"
            )
        else:
            parts.append(f"RAM proc {snapshot['ram_rss_gib']:.2f} GiB")
    return " | ".join(parts)


class StudyLogger:
    """Append terminal logs & JSONL telemetry locally and sync to Drive asynchronously."""

    def __init__(self, local_dir, drive_dir=None, *, sync_interval_seconds=45.0):
        self.local_dir = Path(local_dir)
        self.drive_dir = Path(drive_dir) if drive_dir else None
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.local_dir / "study.log"
        self.telemetry_path = self.local_dir / "telemetry.jsonl"
        self.sync_interval = float(sync_interval_seconds)
        self._start = time.monotonic()
        self._last_sync = 0.0
        self._lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self._sync_thread = None
        # Restore prior session logs from Drive before appending so a new Colab VM never overwrites them.
        if self.drive_dir is not None:
            for path in (self.log_path, self.telemetry_path):
                remote = self.drive_dir / path.name
                if not path.exists() and remote.is_file():
                    copy_file(remote, path)

    def _copy_to_drive(self):
        if self.drive_dir is None:
            return
        with self._sync_lock:
            try:
                for path in (self.log_path, self.telemetry_path):
                    if path.exists():
                        copy_file(path, self.drive_dir / path.name)
                self._last_sync = time.monotonic()
            except Exception as exc:
                # Never crash a training run due to a transient Drive FUSE error.
                print(f"[log-sync warning] {exc}", flush=True)

    def _maybe_sync_async(self):
        if self.drive_dir is None:
            return
        now = time.monotonic()
        if now - self._last_sync < self.sync_interval:
            return
        if self._sync_thread is not None and self._sync_thread.is_alive():
            return
        self._sync_thread = threading.Thread(target=self._copy_to_drive, daemon=True)
        self._sync_thread.start()

    def log(self, message, *, event="info", payload=None, device=None, echo=True, sync_now=False):
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        elapsed_s = round(time.monotonic() - self._start, 2)
        mem = memory_snapshot(device) if device is not None else None
        suffix = f" | {format_memory(mem)}" if mem else ""
        line = f"[{timestamp} | +{elapsed_s:7.1f}s] {message}{suffix}"
        record = {"timestamp": timestamp, "elapsed_seconds": elapsed_s, "event": event, "message": message}
        if payload:
            record.update(payload)
        if mem:
            record["memory"] = mem
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            with self.telemetry_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        if echo:
            print(line, flush=True)
        if sync_now:
            self.flush()
        else:
            self._maybe_sync_async()

    def flush(self):
        """Wait for any background log copy and publish the latest log/telemetry to Drive."""
        if self._sync_thread is not None and self._sync_thread.is_alive():
            self._sync_thread.join(timeout=30.0)
        self._copy_to_drive()
