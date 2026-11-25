"""Physical stores and executor access paths reported by the operating system."""
from __future__ import annotations

import ctypes as ct
import os
import platform
import sys


def _metal_device():
    # MPS and MLX do not expose a Metal registry ID through their Python APIs.
    # Bind the runtime to the reported device only when the system has one.
    ct.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    metal = ct.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    objc = ct.CDLL("/usr/lib/libobjc.A.dylib")
    objc.sel_registerName.argtypes = (ct.c_char_p,)
    objc.sel_registerName.restype = ct.c_void_p
    metal.MTLCopyAllDevices.restype = ct.c_void_p
    metal.MTLCopyAllDevices.argtypes = ()

    def method(result, receiver, selector, arg_types=(), args=()):
        send = ct.CFUNCTYPE(result, ct.c_void_p, ct.c_void_p, *arg_types)(("objc_msgSend", objc))
        return send(receiver, objc.sel_registerName(selector), *args)

    devices = metal.MTLCopyAllDevices()
    if not devices:
        raise RuntimeError("Metal device enumeration returned no result")
    try:
        count = method(ct.c_ulong, devices, b"count")
        if count != 1:
            raise RuntimeError(f"Cannot bind the runtime to a unique Metal device ({count} enumerated)")
        device = method(ct.c_void_p, devices, b"firstObject")
        name = method(ct.c_void_p, device, b"name")
        label = method(ct.c_char_p, name, b"UTF8String").decode(errors="replace")
        return {
            "name": label,
            "registry_id": method(ct.c_uint64, device, b"registryID"),
            "unified": method(ct.c_bool, device, b"hasUnifiedMemory"),
            "recommended_working_set_bytes": method(ct.c_uint64, device, b"recommendedMaxWorkingSetSize"),
            "source": "MTLCopyAllDevices and MTLDevice",
        }
    finally:
        method(None, devices, b"release")


def describe(backend, volume, *, metal=None):
    """Serialize reported facts. Unknown placement is independent of access rates."""
    executors = {"cpu": {"name": platform.processor() or platform.machine(), "source": "platform"}}
    stores = {"host-ram": {"kind": "ram", "source": "OS host memory"}}
    local_store = "host-ram" if backend == "cpu" else None
    paths = {
        "executor-memory": {"executor": backend, "store": local_store, "rate_key": "memory_Bps"},
        "page-cache-read": {"executor": "cpu", "store": "host-ram", "rate_key": "page_cache_Bps"},
        "volume-read": {"executor": "cpu", "store": None, "rate_key": "disk_Bps"},
    }
    if volume is not None:
        volume_id = f"volume:{volume}"
        stores[volume_id] = {"kind": "volume", "source": "stat.st_dev"}
        paths["volume-read"]["store"] = volume_id
    if backend != "cpu":
        executors[backend] = {"name": None, "source": "Runtime executor identity unavailable"}
        if metal:
            executors[backend] = dict(metal, id=f"metal:{metal['registry_id']}")
            if metal["unified"]:
                paths["executor-memory"]["store"] = "host-ram"
            else:
                local_store = f"metal:{metal['registry_id']}:ram"
                stores[local_store] = {"kind": "ram", "source": "MTLDevice.hasUnifiedMemory"}
                paths["executor-memory"]["store"] = local_store
                paths["host-upload"] = {"executor": backend, "from": "host-ram",
                                        "store": local_store, "rate_key": None}
    return {"schema": 1, "executors": executors, "stores": stores, "paths": paths}


def probe(backend, directory):
    volume = os.stat(directory).st_dev
    metal = None
    error = None
    if sys.platform == "darwin" and backend in ("mps", "mlx"):
        try:
            metal = _metal_device()
        except (OSError, RuntimeError, AttributeError) as exc:
            error = str(exc)
    return describe(backend, volume, metal=metal), error
