"""Independently compiled FP16 twins with no GPU event dependency."""
from contextlib import ExitStack, contextmanager
import os
from math import prod
from pathlib import Path
import re
import stat
from threading import Lock

import numpy as np

from .build_ext import _require_platform, load_apple_ane_ext
from .mil_verify import verify_package


_IDENTIFIER = re.compile(r"^[0-9a-fA-F]+(?:_[0-9a-fA-F]+)*$")


def wipe_staged(path, dev, ino):
    """Recover a known stage using its recorded identity. Never discover by glob."""
    _require_platform()
    path = Path(path)
    errors = []
    wiped = 0
    zeros = bytes(65536)

    def check(entry, identity):
        if (entry.st_dev, entry.st_ino) != identity or entry.st_uid != os.getuid():
            raise ValueError("staging identity changed")

    def remove(parent, name, identity):
        nonlocal wiped
        entry = os.stat(name, dir_fd=parent, follow_symlinks=False)
        check(entry, identity)
        directory = stat.S_ISDIR(entry.st_mode)
        if not directory and (not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1):
            raise ValueError("unsafe staged file")
        flags = os.O_DIRECTORY | os.O_RDONLY if directory else os.O_RDWR | os.O_NONBLOCK
        fd = os.open(name, flags | os.O_NOFOLLOW, dir_fd=parent)
        try:
            opened = os.fstat(fd)
            check(opened, identity)
            if directory:
                for child in os.listdir(fd):
                    child_stat = os.stat(child, dir_fd=fd, follow_symlinks=False)
                    remove(fd, child, (dev, child_stat.st_ino))
            else:
                if opened.st_nlink != 1:
                    raise ValueError("linked staged file")
                for offset in range(0, opened.st_size, len(zeros)):
                    chunk = zeros[:opened.st_size - offset]
                    if os.pwrite(fd, chunk, offset) != len(chunk):
                        raise OSError("short staging wipe")
                os.fsync(fd)
                for offset in range(0, opened.st_size, len(zeros)):
                    chunk = zeros[:opened.st_size - offset]
                    if os.pread(fd, len(chunk), offset) != chunk:
                        raise OSError("staging verification failed")
            after = os.stat(name, dir_fd=parent, follow_symlinks=False)
            check(after, identity)
            if directory:
                os.rmdir(name, dir_fd=parent)
            else:
                if after.st_nlink != 1 or after.st_size != opened.st_size:
                    raise ValueError("staged file changed")
                os.unlink(name, dir_fd=parent)
                wiped += opened.st_size
        finally:
            os.close(fd)

    try:
        if not _IDENTIFIER.fullmatch(path.name) or not stat.S_ISDIR(path.lstat().st_mode):
            raise ValueError("invalid ANE staging directory")
        parent = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
        try:
            remove(parent, path.name, (dev, ino))
        finally:
            os.close(parent)
    except (ValueError, OSError) as exc:
        errors.append(str(exc))
    remaining = int(os.path.lexists(path))
    return dict(temp_wipe_status=int(bool(errors or remaining)), wiped_bytes=wiped,
                cleanup_errors=errors, ane_temp_dirs_remaining=remaining)


@contextmanager
def wipeable_inputs(inputs, shape):
    """Pin the original writable exporters through the final host copy."""
    arrays = []
    try:
        for item in inputs:
            view = memoryview(item)
            if view.readonly or not view.c_contiguous:
                raise ValueError("expected writable contiguous input")
            if view.format in ("e", "=e") and view.shape == shape:
                array = np.asarray(view)
            elif view.ndim == 1 and view.format == "B":
                array = np.frombuffer(view, np.float16).reshape(shape)
            else:
                raise ValueError("expected packed bytes or NCHW FP16")
            if not array.flags.aligned:
                raise ValueError("misaligned FP16 input")
            arrays.append(array)
        if not arrays:
            raise ValueError("empty batch")
        yield arrays
    finally:
        for array in arrays:
            array.view(np.uint8).fill(0)


class AneLaneManager:
    """Own two salted programs and one native ring of depth D per serial queue.

    Generation numbers protect returned batches. Native slot generations protect
    individual requests while the pipeline is active. Release each batch after use.
    """
    placement = "dual_unbound"
    lanes = 2
    max_unsatisfied_gpu_waits = 0
    engine_id = "accel"

    def __init__(self, artifact, *, depth=4, weight_dtype="fp16", scrub=True,
                 placement="dual_unbound", ext=None):
        _require_platform()
        if (placement != self.placement or type(depth) is not int or not 1 <= depth <= 4
                or weight_dtype != "fp16" or artifact.spatial_bucket < 32 or scrub is not True):
            raise ValueError("dual_unbound requires FP16, S >= 32, scrub=True and depth 1..4")
        verify_package(artifact)
        self.ext = ext if ext is not None else load_apple_ane_ext()
        self.artifact, self.depth = artifact, depth
        self._lock = Lock()
        self._generation = 0
        self._outputs = {}
        self.unloads = []
        self.cleanup_errors = []
        self.receipt = None
        self.quarantined = False
        with ExitStack() as resources:
            programs = []
            for _ in range(2):
                handle = self.ext.compile_program(artifact.mil_text, artifact.weight_blob,
                                                  artifact.input_shape, artifact.output_shape)
                if handle in programs:
                    raise ValueError("aliased ANE program handle")
                resources.callback(self._unload, handle)
                programs.append(handle)
            self.programs = tuple(programs)
            self.program_info = tuple(self.ext.program_info(p) for p in programs)
            ids = set()
            salts = set()
            for info in self.program_info:
                key = info["hexStringIdentifier"]
                if (not _IDENTIFIER.fullmatch(key) or key.lower() in ids
                        or info["instance_salt"] in salts or info["weight_dtype"] != "fp16"
                        or info["logical_digest"] != artifact.digest_sha256
                        or info["input_shape"] != artifact.input_shape
                        or info["output_shape"] != artifact.output_shape):
                    raise ValueError("aliased or mismatched ANE descriptor")
                ids.add(key.lower())
                salts.add(info["instance_salt"])
            self._episode = self.ext.open_episode(self.programs, depth=depth, scrub=True)
            self._resources = resources.pop_all()

    def _unload(self, handle):
        try:
            receipt = self.ext.unload_program(handle)
            self.unloads.append(receipt)
            if (receipt.get("temp_wipe_status") != 0 or receipt.get("quarantined", True)
                    or receipt.get("temp_bytes_wiped", 0) <= 0 or receipt.get("cleanup_errors")
                    or receipt.get("ane_temp_dirs_remaining") != 0):
                self.cleanup_errors.append("incomplete ANE unload")
        except BaseException as exc:
            self.cleanup_errors.append(str(exc))
            raise

    def run_autonomous_burst(self, inputs, *, depth=None):
        depth = self.depth if depth is None else depth
        if type(depth) is not int or not 1 <= depth <= self.depth:
            raise ValueError("invalid lane depth")
        with wipeable_inputs(inputs, self.artifact.input_shape) as arrays, self._lock:
            if self.receipt is not None or self.quarantined:
                raise RuntimeError("closed or quarantined ANE lanes")
            outputs = ()
            try:
                outputs, stats = self.ext.run_async_pipeline(self._episode, arrays, depth)
                if len(outputs) != len(arrays) or stats["lanes"] != 2 or stats["depth"] != depth:
                    raise RuntimeError("incomplete ANE batch")
                self._generation += 1
                self._outputs[self._generation] = tuple(y.view(np.uint8) for y in outputs)
                return dict(stats, outputs=outputs, placement=self.placement, generation=self._generation)
            except BaseException:
                for y in outputs:
                    y.fill(0)
                self.quarantined = True
                raise

    def _release(self, generation):
        if type(generation) is not int:
            raise ValueError("invalid ANE generation")
        views = self._outputs.get(generation)
        if views is None:
            raise ValueError("stale ANE generation")
        for view in views:
            view.fill(0)
            if view.any():
                self.quarantined = True
                raise RuntimeError("ANE host output wipe failed")
        del self._outputs[generation]

    def release(self, generation):
        with self._lock:
            self._release(generation)

    def close(self):
        with self._lock:
            if self.receipt is not None:
                return self.receipt
            try:
                raw = self.ext.close_episode(self._episode)
                for generation in tuple(self._outputs):
                    self._release(generation)
                self._resources.close()
                info = self.ext.device_info()
            except BaseException:
                self.quarantined = True
                raise
            expected = {i["hexStringIdentifier"] for i in self.program_info}
            slot_bytes = 2 * (prod(self.artifact.input_shape) + prod(self.artifact.output_shape))
            if (len(self.unloads) != 2 or {r["hexStringIdentifier"] for r in self.unloads} != expected
                    or len(raw["wiped_slots"]) != self.lanes * self.depth
                    or raw["allocation_count"] < self.lanes * self.depth * 2
                    or raw["wiped_bytes"] < self.lanes * self.depth * slot_bytes):
                self.cleanup_errors.append("incomplete lane coverage")
            self.quarantined |= bool(info["quarantined"] or self.cleanup_errors)
            self.receipt = dict(raw, live_models=info["live_models"], live_events=info["live_events"],
                                outstanding_waits=info["outstanding_waits"],
                                live_iosurfaces=info["live_iosurfaces"], live_episodes=info["live_episodes"],
                                quarantined=self.quarantined, cleanup_errors=list(self.cleanup_errors),
                                temp_wipe_status=raw.get("temp_wipe_status", 1) or
                                info.get("temp_wipe_status", 1) or int(bool(self.cleanup_errors)),
                                ane_temp_dirs_remaining=sum(r.get("ane_temp_dirs_remaining", 1)
                                                            for r in self.unloads),
                                unloads=self.unloads)
            return self.receipt
