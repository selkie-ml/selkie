"""Check native Metal availability without importing accelerator SDKs."""
import ctypes as ct
import sys


def metal_available():
    if sys.platform != "darwin":
        return False
    try:
        metal = ct.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        create = metal.MTLCreateSystemDefaultDevice
        create.restype = ct.c_void_p
        device = create()
        if not device:
            return False
        release = ct.CDLL("/usr/lib/libobjc.A.dylib").objc_release
        release.argtypes = [ct.c_void_p]
        release.restype = None
        release(device)
        return True
    except (OSError, AttributeError, ct.ArgumentError):
        return False
