"""Small OS primitives. No device discovery or filesystem access at import."""
import ctypes as ct
from functools import lru_cache
import mmap
import os
from pathlib import Path, PureWindowsPath
import signal
import stat
import sys
import tempfile
import threading
import time

IS_WINDOWS: bool = sys.platform == "win32"


def configure_utf8_stdio() -> None:
    """Allow Unicode status symbols on Windows, including redirected output."""
    if not IS_WINDOWS:
        return
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError, AttributeError):
            pass


class _Overlapped(ct.Structure):
    _fields_ = [("Internal", ct.c_size_t), ("InternalHigh", ct.c_size_t),
                ("Offset", ct.c_uint32), ("OffsetHigh", ct.c_uint32),
                ("hEvent", ct.c_void_p)]


class _MemoryStatus(ct.Structure):
    _fields_ = [("dwLength", ct.c_uint32), ("dwMemoryLoad", ct.c_uint32),
                ("ullTotalPhys", ct.c_uint64), ("ullAvailPhys", ct.c_uint64),
                ("ullTotalPageFile", ct.c_uint64), ("ullAvailPageFile", ct.c_uint64),
                ("ullTotalVirtual", ct.c_uint64), ("ullAvailVirtual", ct.c_uint64),
                ("ullAvailExtendedVirtual", ct.c_uint64)]


class _FileInformation(ct.Structure):
    """BY_HANDLE_FILE_INFORMATION. FILETIME consists of two DWORDs."""
    _fields_ = [("dwFileAttributes", ct.c_uint32),
                ("ftCreationTime", ct.c_uint32 * 2), ("ftLastAccessTime", ct.c_uint32 * 2),
                ("ftLastWriteTime", ct.c_uint32 * 2), ("dwVolumeSerialNumber", ct.c_uint32),
                ("nFileSizeHigh", ct.c_uint32), ("nFileSizeLow", ct.c_uint32),
                ("nNumberOfLinks", ct.c_uint32), ("nFileIndexHigh", ct.c_uint32),
                ("nFileIndexLow", ct.c_uint32)]


@lru_cache(maxsize=1)
def _kernel32():
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    # Both functions take reserved, length-low, length-high and OVERLAPPED.
    region = [ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.POINTER(_Overlapped)]
    kernel.LockFileEx.argtypes = [ct.c_void_p, ct.c_uint32, *region]
    kernel.UnlockFileEx.argtypes = [ct.c_void_p, *region]
    kernel.GlobalMemoryStatusEx.argtypes = [ct.POINTER(_MemoryStatus)]
    kernel.FreeLibrary.argtypes = [ct.c_void_p]
    kernel.CreateFileW.argtypes = [ct.c_wchar_p, ct.c_uint32, ct.c_uint32, ct.c_void_p,
                                   ct.c_uint32, ct.c_uint32, ct.c_void_p]
    kernel.CreateFileW.restype = ct.c_void_p
    kernel.GetFileInformationByHandle.argtypes = [ct.c_void_p, ct.POINTER(_FileInformation)]
    kernel.CloseHandle.argtypes = [ct.c_void_p]
    for fn in (kernel.LockFileEx, kernel.UnlockFileEx, kernel.GlobalMemoryStatusEx,
               kernel.FreeLibrary, kernel.GetFileInformationByHandle, kernel.CloseHandle):
        fn.restype = ct.c_int
    return kernel


def win_is_reparse(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _win_handle_identity(handle) -> tuple[int, int, int, int, int]:
    info = _FileInformation()
    if not _kernel32().GetFileInformationByHandle(handle, ct.byref(info)):
        raise ct.WinError(ct.get_last_error())
    return (info.dwFileAttributes, info.nNumberOfLinks, info.dwVolumeSerialNumber,
            info.nFileIndexHigh, info.nFileIndexLow)


def win_fd_identity(fd: int) -> tuple[int, int, int, int, int]:
    import msvcrt
    return _win_handle_identity(msvcrt.get_osfhandle(fd))


def win_close_handle(handle) -> None:
    if not _kernel32().CloseHandle(handle):
        raise ct.WinError(ct.get_last_error())


def win_open_dir_handle(path: Path) -> tuple[int, tuple[int, int, int]]:
    # FILE_LIST_DIRECTORY makes NTFS enforce the share mask. Sharing only
    # read/write allows concurrent pins while blocking rename and deletion.
    handle = _kernel32().CreateFileW(str(path), 0x00000001, 3, None, 3, 0x02000000 | 0x00200000, None)
    if handle == ct.c_void_p(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        attrs, _, volume, high, low = _win_handle_identity(handle)
        if not attrs & stat.FILE_ATTRIBUTE_DIRECTORY or attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise PermissionError(f"unsafe directory {path}")
        return handle, (volume, high, low)
    except BaseException:
        win_close_handle(handle)
        raise


def win_verify_dir_path(path: Path, expected_id: tuple[int, int, int]) -> None:
    # Recheck the chain and identity while the transaction holds its pins.
    # The verification handle requests no DELETE access, so it can coexist.
    for component in (*reversed(path.parents), path):
        if win_is_reparse(component):
            raise PermissionError(f"unsafe directory {component}")
    handle, current = win_open_dir_handle(path)
    try:
        if current != expected_id:
            raise PermissionError(f"directory replaced: {path}")
    finally:
        win_close_handle(handle)


def lock_file(fd: int, *, shared: bool = False, nonblocking: bool = False) -> None:
    """Lock from byte zero, independent of the descriptor's seek position."""
    if not IS_WINDOWS:
        import fcntl
        fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
                    | (fcntl.LOCK_NB if nonblocking else 0))
        return
    import msvcrt
    flags = (0 if shared else 0x2) | (0x1 if nonblocking else 0)
    if not _kernel32().LockFileEx(msvcrt.get_osfhandle(fd), flags, 0, 1, 0, ct.byref(_Overlapped())):
        error = ct.get_last_error()
        if error in (33, 997):  # ERROR_LOCK_VIOLATION, ERROR_IO_PENDING
            raise BlockingIOError(error, ct.FormatError(error))
        raise ct.WinError(error)


def unlock_file(fd: int) -> None:
    if not IS_WINDOWS:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    import msvcrt
    if not _kernel32().UnlockFileEx(msvcrt.get_osfhandle(fd), 0, 1, 0, ct.byref(_Overlapped())):
        raise ct.WinError(ct.get_last_error())


def fsync_dir(path_or_fd: Path | str | int) -> None:
    if IS_WINDOWS:
        return
    if isinstance(path_or_fd, int):
        os.fsync(path_or_fd)
        return
    fd = os.open(path_or_fd, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def win_retry_sharing(operation) -> None:
    for attempt in range(5):
        try:
            operation()
            return
        except OSError as exc:
            if attempt == 4 or getattr(exc, "winerror", None) not in (5, 32):
                raise
            time.sleep(.005 * 2**attempt)


def atomic_replace(src: Path | str, dst: Path | str, *, src_dir_fd: int | None = None,
                   dst_dir_fd: int | None = None, fsync_parent: bool = False,
                   before_replace=None) -> None:
    if not IS_WINDOWS:
        if before_replace is not None:
            before_replace()
        os.replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
        if fsync_parent:
            fsync_dir(dst_dir_fd if dst_dir_fd is not None else Path(dst).parent)
        return

    def replace():
        if before_replace is not None:
            before_replace()
        os.replace(src, dst)

    win_retry_sharing(replace)


def default_cache_dir(subdir: str = "") -> Path:
    relative = PureWindowsPath(subdir)
    if relative.anchor or any(part.rstrip(" ") == ".." for part in relative.parts):
        raise ValueError("expected a relative cache subdirectory")
    if IS_WINDOWS:
        local = os.environ.get("LOCALAPPDATA")
        root = Path(local) / "selkie" / "cache" if local else Path(tempfile.gettempdir()) / "selkie_cache"
    elif sys.platform.startswith("linux") and Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK):
        root = Path("/dev/shm/.selkie_cache")
    else:
        root = Path.home() / ".cache" / "selkie"
    return root / subdir


def madvise_dontneed(mm: mmap.mmap, offset: int = 0, length: int = 0) -> None:
    if not IS_WINDOWS and hasattr(mm, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
        mm.madvise(mmap.MADV_DONTNEED, offset, length)


def total_ram_bytes() -> int | None:
    if IS_WINDOWS:
        status = _MemoryStatus()
        status.dwLength = ct.sizeof(status)
        if _kernel32().GlobalMemoryStatusEx(ct.byref(status)):
            return status.ullTotalPhys or None
        return None
    try:
        pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and size > 0:
            return pages * size
    except (AttributeError, ValueError, OSError):
        pass
    try:
        with open("/proc/meminfo", encoding="ascii") as info:
            for line in info:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def logical_cpu_count() -> int:
    return os.cpu_count() or 1


def windows_cpu_brand() -> str | None:
    if IS_WINDOWS:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip() or None
        except (ImportError, OSError, AttributeError):
            pass
    return None


def run_with_timeout(timeout_s: float, fn, *args, timeout_exc=TimeoutError, **kwargs):
    """A timed-out daemon may finish later. Leave any caller-owned alarm intact."""
    def expire(*_):
        raise timeout_exc("time budget exhausted")

    if timeout_s <= 0:
        expire()
    if (not IS_WINDOWS and hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
            and threading.current_thread() is threading.main_thread()):
        private = (signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
                   and signal.getitimer(signal.ITIMER_REAL) == (0., 0.))
        if private:
            deadline = time.monotonic() + timeout_s
            signal.signal(signal.SIGALRM, expire)
            try:
                signal.setitimer(signal.ITIMER_REAL, timeout_s)
                return fn(*args, **kwargs)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, signal.SIG_DFL)
                if time.monotonic() >= deadline:
                    expire()

    def work():
        nonlocal result, error
        try:
            result = fn(*args, **kwargs)
        except BaseException as exc:
            error = exc

    result = error = None
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        expire()
    if error is not None:
        raise error
    return result


_library_lock = threading.Lock()


def free_library(lib) -> bool:
    """Release each loader reference once, including shared finalizer tokens."""
    if not IS_WINDOWS or lib is None:
        return False
    with _library_lock:
        owner = vars(lib).get("_selkie_owner", lib)
        if not owner._handle or not _kernel32().FreeLibrary(ct.c_void_p(owner._handle)):
            return False
        owner._handle = 0
        return True
