"""The vm_stat, sysctl and IOAccelerator counters used by the local monitor."""
from __future__ import annotations

import atexit
import ctypes as C
import os
import sys

_U32 = C.c_uint32
_U64 = C.c_uint64
_PTR = C.c_void_p


class VMStats(C.Structure):
    # mach/vm_statistics.h, through HOST_VM_INFO64_REV2_COUNT.
    _fields_ = [(name, _U32) for name in ("free", "active", "inactive", "wired")] + [
        (name, _U64) for name in ("zero_fill", "reactivations", "pageins", "pageouts", "faults",
                                  "cow_faults", "lookups", "hits", "purges")
    ] + [(name, _U32) for name in ("purgeable", "speculative")] + [
        (name, _U64) for name in ("decompressions", "compressions", "swapins", "swapouts")
    ] + [(name, _U32) for name in ("compressor", "throttled", "external", "internal")] + [
        ("uncompressed", _U64), ("swapped", _U64)
    ]


class SwapUsage(C.Structure):
    _fields_ = [("total", _U64), ("available", _U64), ("used", _U64), ("page_size", _U32), ("encrypted", _U32)]


def _method(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


if sys.platform == "darwin":
    _system = C.CDLL("/usr/lib/libSystem.B.dylib")
    _sysctl = _method(_system, "sysctlbyname", C.c_int, C.c_char_p, _PTR, C.POINTER(C.c_size_t),
                      _PTR, C.c_size_t)
    _host_port = _method(_system, "mach_host_self", _U32)()
    _host_stats = _method(_system, "host_statistics64", C.c_int, _U32, C.c_int, _PTR, C.POINTER(_U32))
else:
    _sysctl = _host_stats = None


def _read_sysctl(name, obj):
    n = C.c_size_t(C.sizeof(obj))
    return obj if _sysctl and _sysctl(name.encode(), C.byref(obj), C.byref(n), None, 0) == 0 else None


def sysctl(name):
    if name == "machdep.cpu.brand_string":
        value = _read_sysctl(name, C.create_string_buffer(256))
        return value.value.decode() if value is not None else ""
    value = _read_sysctl(name, _U64() if name == "hw.memsize" else _U32())
    return str(value.value) if value is not None else ""


def swap():
    value = _read_sysctl("vm.swapusage", SwapUsage())
    return (value.used, value.total) if value is not None else (0, 0)


def vm_stat():
    if _host_stats is None:
        return {}
    value = VMStats()
    n = _U32(C.sizeof(value) // C.sizeof(_U32))
    if _host_stats(_host_port, 4, C.byref(value), C.byref(n)) != 0:
        return {}
    page = os.sysconf("SC_PAGE_SIZE")
    return {
        "page": page,
        "Pages free": max(0, value.free - value.speculative) * page,
        "Pages active": value.active * page,
        "Pages inactive": value.inactive * page,
        "Pages wired down": value.wired * page,
        "Pages purgeable": value.purgeable * page,
        "Pages speculative": value.speculative * page,
        "Pages occupied by compressor": value.compressor * page,
        "Pages stored in compressor": value.uncompressed * page,
        "File-backed pages": value.external * page,
        "Anonymous pages": value.internal * page,
        "Swapins": value.swapins * page,
        "Swapouts": value.swapouts * page,
    }


class GPUReader:
    """IOKit registry access after oMLX's system_sampler.py (Apache-2.0)."""

    def __init__(self):
        self.service = 0
        self.keys = []
        if sys.platform != "darwin":
            return
        io = C.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        cf = C.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        match = _method(io, "IOServiceMatching", _PTR, C.c_char_p)
        first = _method(io, "IOServiceGetMatchingService", _U32, _U32, _PTR)
        create_string = _method(cf, "CFStringCreateWithCString", _PTR, _PTR, C.c_char_p, _U32)
        self.prop = _method(io, "IORegistryEntryCreateCFProperty", _PTR, _U32, _PTR, _PTR, _U32)
        self.get = _method(cf, "CFDictionaryGetValue", _PTR, _PTR, _PTR)
        self.number = _method(cf, "CFNumberGetValue", C.c_bool, _PTR, C.c_long, _PTR)
        self.release = _method(cf, "CFRelease", None, _PTR)
        self.release_service = _method(io, "IOObjectRelease", C.c_int, _U32)
        matching = match(b"IOAccelerator")
        self.service = first(0, matching) if matching else 0
        if self.service:
            self.keys = [create_string(None, label, 0x08000100) for label in (
                b"PerformanceStatistics", b"Device Utilization %", b"In use system memory")]
            atexit.register(self.close)

    def sample(self):
        if not self.service or not all(self.keys):
            return None
        stats = self.prop(self.service, self.keys[0], None, 0)
        if not stats:
            return None
        try:
            values = []
            for key in self.keys[1:]:
                ref = self.get(stats, key)
                val = C.c_int64()
                values.append(val.value if ref and self.number(ref, 4, C.byref(val)) else None)
            return tuple(values) if values[0] is not None else None
        finally:
            self.release(stats)

    def close(self):
        for ref in self.keys:
            if ref:
                self.release(ref)
        self.keys.clear()
        if self.service:
            self.release_service(self.service)
            self.service = 0


GPU = GPUReader()
