"""Self-contained macOS memory guard for MiniCPM5-15B-A2.5B on 16 GB Apple Silicon.

Mirrors bonsai-fast/bonsai/guard.py while strictly avoiding `set_wired_limit` (known to hang
macOS or corrupt verify logits under pressure):
  - ram_gate(need_gb)         refuse before loading if wired + need + 2.5 GiB reserve > RAM
  - cap_cache(mb, limit_gb)   cap MLX buffer cache (default 256 MB) and hard MLX memory limit
  - phys_footprint(pid)       macOS proc_pid_rusage RUSAGE_INFO_V2 phys_footprint (includes Metal)
  - start_watchdog()          exit (code 3) on sustained CRITICAL pressure or runaway swap
  - red_only_watchdog()       5 s sustained CRITICAL (level 4) + runaway swap server guard
"""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import threading
import time

MLX_LIMIT_GB = float(os.environ.get("MINICPM5_MLX_LIMIT_GB", "6.2"))
DEFAULT_CACHE_MB = int(os.environ.get("MINICPM5_MLX_CACHE_MB", "128"))
DEFAULT_MAX_PHYS_GB = float(os.environ.get("MINICPM5_MAX_PHYS_GB", "7.2"))
RESERVE_GIB = 2.5
RESERVE_GB = RESERVE_GIB * 1.073741824


def _vm_stat() -> tuple[int, str]:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    m = re.search(r"page size of (\d+)", out)
    page = int(m.group(1)) if m else 16384
    return page, out


def _vm_pages(out: str, key: str) -> int:
    m = re.search(rf"{re.escape(key)}:\s+(\d+)", out)
    return int(m.group(1)) if m else 0


def ram_bytes() -> int:
    return int(
        subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
    )


def wired_bytes() -> int:
    page, out = _vm_stat()
    return _vm_pages(out, "Pages wired down") * page


def pressure() -> int:
    try:
        return int(
            subprocess.run(
                ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            or 1
        )
    except (OSError, ValueError):
        return 1


def swap_mb() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    try:
        return float(out.split("used =")[1].split("M")[0])
    except (IndexError, ValueError):
        return 0.0


def wired_gb() -> float:
    return wired_bytes() / 1e9


def swapouts_mb() -> float:
    page, out = _vm_stat()
    return _vm_pages(out, "Swapouts") * page / (1024 * 1024)


def avail_gb() -> float:
    """Reclaimable RAM (total minus wired, anonymous, and compressor pages)."""
    page, out = _vm_stat()
    total = ram_bytes()
    used = (
        _vm_pages(out, "Pages wired down")
        + _vm_pages(out, "Anonymous pages")
        + _vm_pages(out, "Pages occupied by compressor")
    ) * page
    return (total - used) / 1e9


def phys_footprint(pid: int | None = None) -> int:
    """macOS phys_footprint of a process in bytes (includes Metal GPU buffers); 0 if unavailable."""
    class _RUsageV2(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
            (n, ctypes.c_uint64)
            for n in (
                "user",
                "system",
                "pkg_idle_wkups",
                "interrupt_wkups",
                "pageins",
                "wired_size",
                "resident_size",
                "phys_footprint",
                "start",
                "exit",
                "child_user",
                "child_system",
                "child_pkg_idle_wkups",
                "child_interrupt_wkups",
                "child_pageins",
                "child_elapsed",
                "diskio_bytesread",
                "diskio_byteswritten",
            )
        ]

    target_pid = os.getpid() if pid is None else int(pid)
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        ri = _RUsageV2()
        if lib.proc_pid_rusage(target_pid, 2, ctypes.byref(ri)) == 0:
            return int(ri.phys_footprint)
    except (OSError, AttributeError):
        pass
    return 0


def phys_footprint_mb(pid: int | None = None) -> float:
    return phys_footprint(pid) / (1024 * 1024)


def preflight_check(
    need_gb: float,
    reserve_gb: float = RESERVE_GB,
    ram_total_bytes: int | None = None,
    wired_total_bytes: int | None = None,
) -> dict:
    """Pure check returning headroom dict without exiting."""
    total_b = ram_bytes() if ram_total_bytes is None else int(ram_total_bytes)
    wired_b = wired_bytes() if wired_total_bytes is None else int(wired_total_bytes)
    total_gb = total_b / 1e9
    wd_gb = wired_b / 1e9
    room_gb = total_gb - wd_gb - reserve_gb
    ok = need_gb <= room_gb
    return {
        "ok": ok,
        "need_gb": round(need_gb, 3),
        "room_gb": round(room_gb, 3),
        "ram_gb": round(total_gb, 3),
        "wired_gb": round(wd_gb, 3),
        "reserve_gb": round(reserve_gb, 3),
        "reason": ""
        if ok
        else f"need {need_gb:.2f} GB but only {room_gb:.2f} GB is safe to use (reserve {reserve_gb:.2f} GB)",
    }


def ram_gate(need_gb: float, label: str = "", reserve_gb: float = RESERVE_GB) -> None:
    """Refuse to launch unless wired + need + >=2.5 GiB reserve fits in physical RAM."""
    res = preflight_check(need_gb, reserve_gb=reserve_gb)
    av, sw = avail_gb(), swap_mb()
    print(
        f"RAM gate {label}: need {need_gb:.2f} GB; room {res['room_gb']:.2f} GB "
        f"(RAM {res['ram_gb']:.1f} - wired {res['wired_gb']:.2f} - {reserve_gb:.2f} reserve); "
        f"free without swapping {av:.2f} GB; swap {sw:.0f} MB",
        flush=True,
    )
    if not res["ok"]:
        sys.exit(f"RAM GATE: {res['reason']}. Not launching.")


def cap_cache(mb: int = DEFAULT_CACHE_MB, limit_gb: float = MLX_LIMIT_GB) -> None:
    """Cap MLX buffer cache (default 256 MB) and hard MLX memory limit.

    Intentionally NEVER calls mx.set_wired_limit().
    """
    import mlx.core as mx

    mx.set_cache_limit(int(mb) * 2**20)
    mx.set_memory_limit(int(limit_gb * 1e9))


def auto_expert_budget_mb(non_expert_gb: float = 1.65, reserve_free_gb: float = 2.2, max_16g_mb: int = 4300) -> int:
    """Compute a safe LES expert budget (MB) that stays green (pressure=1, 0 swap) alongside working apps."""
    total_gb = ram_bytes() / 1e9
    av = avail_gb()
    # Target: total phys_footprint <= min(avail_gb - 1.2, total - wired - 2.68)
    room_phys = min(total_gb - wired_gb() - RESERVE_GB, max(3.5, av - 0.8))
    if total_gb <= 18.0:
        room_phys = min(room_phys, (max_16g_mb / 1024.0) + non_expert_gb)
    budget_mb = int(max(1400.0, (room_phys - non_expert_gb) * 1024.0))
    if total_gb <= 18.0:
        budget_mb = min(budget_mb, max_16g_mb)
    return budget_mb


def start_watchdog(
    on_trip=None,
    warn_s: float = 1.5,
    level: int = 4,
    min_avail_gb: float | None = None,
    max_swap_mb: float | None = 1024.0,
    max_phys_gb: float | None = DEFAULT_MAX_PHYS_GB,
) -> threading.Thread:
    """Stop the process (code 3) on sustained CRITICAL pressure (>1.5 s), self phys_footprint breach, or runaway swap."""
    so0 = swapouts_mb()
    name = "CRITICAL (red)" if level >= 4 else "WARN/CRITICAL"
    total_gb = ram_bytes() / 1e9
    eff_max_phys = max_phys_gb if (max_phys_gb is not None and total_gb <= 18.0) else None

    def run() -> None:
        warn_since = None
        while True:
            lv = pressure()
            av = avail_gb() if min_avail_gb is not None else None
            so = swapouts_mb() - so0 if max_swap_mb is not None else None
            pf_gb = phys_footprint() / 1e9 if eff_max_phys is not None else 0.0
            now = time.time()
            warn_since = (warn_since or now) if lv >= level else None
            why = (
                f"pressure {name} for {now - warn_since:.1f} s"
                if warn_since and now - warn_since >= warn_s
                else f"self phys_footprint {pf_gb:.2f} GB > {eff_max_phys:.2f} GB cap"
                if eff_max_phys is not None and pf_gb > eff_max_phys
                else f"only {av:.2f} GB reclaimable"
                if av is not None and av < min_avail_gb
                else f"{so:.0f} MB newly swapped"
                if so is not None and so > max_swap_mb
                else None
            )
            if why:
                print(f"\nWATCHDOG: {why} (pressure {lv}, phys {pf_gb:.2f} GB) -> exiting", flush=True)
                if on_trip:
                    on_trip(why)
                os._exit(3)
            time.sleep(0.25)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def red_only_watchdog(
    on_trip=None,
    red_s: float = 1.5,
    max_swap_mb: float | None = 1024.0,
    max_phys_gb: float | None = DEFAULT_MAX_PHYS_GB,
) -> threading.Thread:
    """Server watchdog: exit after `red_s` (1.5 s) of sustained CRITICAL pressure, phys cap breach, or runaway swap."""
    return start_watchdog(
        on_trip,
        warn_s=red_s,
        level=4,
        min_avail_gb=None,
        max_swap_mb=max_swap_mb,
        max_phys_gb=max_phys_gb,
    )
