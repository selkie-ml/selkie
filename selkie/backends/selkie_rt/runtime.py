"""Immutable serving receipts for exact, anchor and hybrid copy proposals.

A session owns one episode. Bind independent gpu, accel and cpu capsules or
adapters. Without explicit plan inputs run_tick dispatches all bound engines.
With plan inputs it dispatches admitted roles only. A plain no-argument
callable is synchronous and stateless. Stateful Python engines must expose
submit(args), wait(ticket, timeout_ms), wipe() and device_info(). A wait must
drain before returning or raising. No adapter receives arena pointers.

Candidates are (tail, source, order, survival). Plans map widths to
(tokens, parents, width, route, forecast_el, source_tags). No lexical,
byte or hapax sources are active. Inputs are copied during the call.
"""
import ctypes
from dataclasses import astuple, dataclass
import subprocess

from ...runtime import FrozenServingPlan
from ...runtime.credit_kkt import RealizedCreditEntry, is_credit_funded_exact
from .build_ext import build_ext, load_rcb


def is_credit_funded_native(entry: RealizedCreditEntry) -> bool:
    """Evaluate one credit entry in C, using the integer reference if no compiler exists."""
    if type(entry) is not RealizedCreditEntry or not entry.fits_wire():
        return False
    lib = load_rcb()
    if lib is None:
        return is_credit_funded_exact(entry)
    words = (ctypes.c_uint64 * 10)(*astuple(entry))
    return bool(lib.selkie_rt_rcb_funded(words))


def load_selkie_rt_ext(*, tracked=False):
    return build_ext(tracked)


def selkie_rt_available():
    try:
        return load_selkie_rt_ext().abi_info()["abi_version"] == 1
    except (OSError, ImportError, subprocess.CalledProcessError):
        return False


@dataclass(frozen=True, slots=True)
class RtWipeReceipt:
    verify_zero_u64: int
    wiped_bytes: int
    allocation_count: int
    wiped_allocation_count: int
    verified_zero: bool
    residency_detached: bool
    quarantined: bool
    live_resources: int
    status: int
    clean: bool


class SelkieRtSession:
    """Use as a context manager or call open_episode and close explicitly."""

    def __init__(self, plan, *, gpu=None, accel=None, cpu=None, arena_bytes=16 << 20,
                 terminal_ids=(), vocab_size=None, tracked=False,
                 prefix_sam_max_tokens=0, prefix_sam_min_match=3):
        if isinstance(plan, FrozenServingPlan):
            plan = plan.to_binary()
        self._native = load_selkie_rt_ext(tracked=tracked).Session(
            plan, gpu, accel, cpu, arena_bytes, tuple(terminal_ids), vocab_size,
            prefix_sam_max_tokens, prefix_sam_min_match)
        self._open = False

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._native, name)

    def open_episode(self):
        self._native.open_episode()
        self._open = True
        return self

    def __enter__(self):
        return self if self._open and not self.is_closed() else self.open_episode()

    def __exit__(self, exc_type, exc, tb):
        report = self.close()
        if not report["all_clean"] and exc is None:
            raise RuntimeError("serving teardown failed, session quarantined")
