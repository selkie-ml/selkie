"""Production scheduler parity, optional dependencies and offline hardware probes."""
import ast
import inspect
from math import ceil
import os
from pathlib import Path
import subprocess
import sys

import pytest

from selkie import frames, target
from selkie.backends.metal4 import cascade_schedule as cs, inkling_ms_spec_cascade_attn as ca
from selkie.hw_detect import detect_hardware
from selkie.models import inkling
from selkie.probe import detect_cache_knee


# Captured from inkling_ms_spec_cascade_attn at 9215fc90, before deduplication.
# Each (prefix, suffix) row lists (mode, q_macro, sk_p1, sk_priv) in shape order.
_SHAPES = ((1, 4), (1, 8), (5, 1), (5, 4), (16, 4), (32, 4))
S = ("single_pass", 0, 0, 1)
C, F = "cascade_conc", "cascade_fused"
_PRODUCTION = {
    (0, 32): (S, S, S, S, S, S),
    (0, 64): (S, S, S, S, S, S),
    (0, 128): (S, S, S, S, S, S),
    (0, 256): (S, S, S, S, S, S),
    (0, 512): ((C, 16, 0, 4), (C, 16, 0, 4), (C, 16, 0, 2), (C, 16, 0, 2), S, (C, 16, 0, 4)),
    (0, 768): ((C, 16, 0, 4), (C, 16, 0, 4), (C, 16, 0, 2), (C, 16, 0, 2), S, (C, 16, 0, 4)),
    (0, 1024): ((C, 16, 0, 4), (C, 16, 0, 4), (C, 16, 0, 2), (C, 16, 0, 2), (C, 16, 0, 4), (C, 16, 0, 4)),
    (64, 32): (S, S, S, S, S, S),
    (64, 64): (S, S, S, S, S, S),
    (64, 128): (S, S, S, S, S, S),
    (64, 256): (S, S, S, S, S, (C, 32, 1, 2)),
    (64, 512): (S, (C, 16, 1, 2), S, (C, 16, 1, 2), S, (C, 32, 1, 2)),
    (64, 768): ((C, 16, 1, 2), (C, 16, 1, 4), (C, 16, 1, 2), (C, 16, 1, 2), (C, 16, 1, 4), (C, 32, 1, 4)),
    (64, 1024): ((C, 16, 1, 2), (C, 16, 1, 4), (C, 16, 1, 2), (C, 16, 1, 2), (C, 16, 1, 4), (C, 32, 1, 4)),
    (128, 32): (S, S, S, S, S, (F, 32, 2, 0)),
    (128, 64): (S, S, S, S, S, (F, 32, 2, 0)),
    (128, 128): (S, S, S, S, S, (F, 32, 2, 0)),
    (128, 256): (S, (C, 16, 2, 2), S, S, (C, 32, 2, 1), (C, 32, 2, 2)),
    (128, 512): ((C, 16, 2, 2), (C, 16, 2, 4), (C, 16, 2, 2), (C, 16, 2, 2), (C, 16, 1, 1), (C, 32, 2, 2)),
    (128, 768): ((C, 16, 2, 4), (C, 16, 2, 4), (C, 16, 2, 2), (C, 16, 2, 2), (C, 32, 2, 4), (C, 32, 2, 4)),
    (128, 1024): ((C, 16, 2, 4), (C, 16, 2, 4), (C, 16, 2, 2), (C, 16, 2, 2), (C, 16, 1, 4), (C, 32, 2, 4)),
    (255, 32): (S, (C, 16, 4, 1), S, S, (F, 32, 4, 0), (F, 32, 2, 0)),
    (255, 64): (S, (C, 16, 4, 1), S, S, (F, 32, 4, 0), (F, 32, 2, 0)),
    (255, 128): ((C, 16, 4, 1), (C, 16, 4, 2), (C, 16, 4, 1), (C, 16, 2, 1), (F, 32, 4, 0), (C, 32, 2, 1)),
    (255, 256): ((C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 2, 1), (C, 32, 4, 1), (C, 32, 2, 1)),
    (255, 512): ((C, 16, 4, 4), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 2, 2), (C, 32, 2, 1), (C, 32, 2, 2)),
    (255, 768): ((C, 16, 4, 4), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 2, 2), (C, 32, 4, 4), (C, 32, 2, 4)),
    (255, 1024): ((C, 16, 4, 4), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 2, 2), (C, 32, 4, 4), (C, 32, 2, 4)),
    (256, 32): (S, (C, 16, 4, 1), S, S, (F, 32, 4, 0), (F, 32, 2, 0)),
    (256, 64): (S, (C, 16, 4, 1), S, S, (F, 32, 4, 0), (F, 32, 2, 0)),
    (256, 128): ((C, 16, 4, 1), (C, 16, 4, 2), (C, 16, 4, 1), (C, 16, 2, 1), (F, 32, 4, 0), (C, 32, 2, 1)),
    (256, 256): ((C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 2, 1), (C, 32, 4, 1), (C, 32, 2, 1)),
    (256, 512): ((C, 16, 4, 4), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 2, 2), (C, 32, 2, 1), (C, 32, 2, 2)),
    (256, 768): ((C, 16, 4, 4), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 2, 2), (C, 32, 4, 4), (C, 32, 2, 4)),
    (256, 1024): ((C, 16, 4, 4), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 2, 2), (C, 32, 4, 4), (C, 32, 2, 4)),
    (320, 32): (S, (C, 16, 4, 1), S, S, (F, 32, 4, 0), (F, 32, 2, 0)),
    (320, 64): (S, (C, 16, 4, 1), S, S, (F, 32, 4, 0), (F, 32, 2, 0)),
    (320, 128): (S, (C, 16, 4, 1), S, (C, 16, 2, 1), (F, 32, 4, 0), (C, 32, 2, 1)),
    (320, 256): ((C, 16, 4, 1), (C, 16, 4, 2), (C, 16, 4, 1), (C, 16, 2, 1), (C, 32, 4, 1), (C, 32, 2, 1)),
    (320, 512): ((C, 16, 4, 2), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 2, 2), (C, 32, 4, 1), (C, 32, 2, 2)),
    (320, 768): ((C, 16, 4, 4), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 2, 2), (C, 32, 4, 4), (C, 32, 2, 4)),
    (320, 1024): ((C, 16, 4, 4), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 2, 2), (C, 32, 4, 4), (C, 32, 2, 4)),
    (511, 32): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (C, 16, 4, 1), (F, 32, 4, 0), (F, 32, 4, 0)),
    (511, 64): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (C, 16, 4, 1), (F, 32, 4, 0), (F, 32, 4, 0)),
    (511, 128): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (C, 16, 2, 1), (C, 32, 4, 1), (C, 32, 2, 1)),
    (511, 256): ((C, 16, 4, 1), (C, 16, 4, 2), (C, 16, 4, 1), (C, 16, 2, 1), (C, 32, 4, 1), (C, 32, 2, 1)),
    (511, 512): ((C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 2, 1), (C, 32, 4, 1), (C, 32, 2, 2)),
    (511, 768): ((C, 16, 4, 4), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 2, 2), (C, 32, 4, 1), (C, 32, 2, 4)),
    (511, 1024): ((C, 16, 4, 4), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 2, 2), (C, 32, 4, 4), (C, 32, 2, 4)),
    (767, 32): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1), (C, 32, 2, 1)),
    (767, 64): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1), (C, 32, 2, 1)),
    (767, 128): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 1)),
    (767, 256): ((C, 16, 4, 1), (C, 16, 4, 2), (C, 16, 4, 1), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 1)),
    (767, 512): ((C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 2)),
    (767, 768): ((C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 2, 1), (C, 32, 4, 1), (C, 32, 2, 4)),
    (767, 1024): ((C, 16, 4, 4), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 4, 2), (C, 32, 4, 4), (C, 32, 2, 4)),
    (768, 32): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1), (C, 32, 2, 1)),
    (768, 64): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1), (C, 32, 2, 1)),
    (768, 128): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 1)),
    (768, 256): ((C, 16, 4, 1), (C, 16, 4, 2), (C, 16, 4, 1), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 1)),
    (768, 512): ((C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 2)),
    (768, 768): ((C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 2, 1), (C, 32, 4, 1), (C, 32, 2, 4)),
    (768, 1024): ((C, 16, 4, 4), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 4, 2), (C, 32, 4, 4), (C, 32, 2, 4)),
    (1024, 32): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1), (C, 32, 2, 1)),
    (1024, 64): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1), (C, 32, 2, 1)),
    (1024, 128): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 1)),
    (1024, 256): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 1)),
    (1024, 512): ((C, 16, 4, 1), (C, 16, 4, 2), (C, 16, 4, 1), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 2)),
    (1024, 768): ((C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 4, 2), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 4)),
    (1024, 1024): ((C, 16, 4, 2), (C, 16, 4, 4), (C, 16, 4, 2), (C, 16, 4, 2), (C, 32, 4, 4), (C, 32, 2, 4)),
    (2048, 32): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (F, 32, 8, 0), (F, 32, 8, 0), (F, 32, 4, 0)),
    (2048, 64): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (F, 32, 8, 0), (F, 32, 8, 0), (F, 32, 4, 0)),
    (2048, 128): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1), (C, 32, 2, 1)),
    (2048, 256): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1), (C, 32, 2, 1)),
    (2048, 512): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 2)),
    (2048, 768): ((F, 16, 8, 0), (C, 16, 4, 2), (F, 16, 8, 0), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 4)),
    (2048, 1024): ((C, 16, 4, 1), (C, 16, 4, 2), (C, 16, 4, 1), (C, 16, 4, 1), (C, 32, 4, 4), (C, 32, 2, 4)),
    (4096, 32): ((F, 16, 8, 0), (F, 16, 8, 0), (F, 16, 8, 0), (F, 32, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1)),
    (4096, 64): ((F, 16, 8, 0), (F, 16, 8, 0), (F, 16, 8, 0), (F, 32, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1)),
    (4096, 128): ((F, 16, 8, 0), (F, 16, 8, 0), (F, 16, 8, 0), (F, 32, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1)),
    (4096, 256): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1), (C, 32, 4, 1)),
    (4096, 512): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (F, 32, 8, 0), (C, 32, 4, 1), (C, 32, 2, 2)),
    (4096, 768): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (C, 16, 4, 1), (C, 32, 4, 1), (C, 32, 2, 4)),
    (4096, 1024): ((F, 16, 8, 0), (C, 16, 4, 1), (F, 16, 8, 0), (C, 16, 4, 1), (C, 32, 4, 4), (C, 32, 2, 4)),
}


def test_cascade_production_picks():
    assert len(_PRODUCTION) * len(_SHAPES) == 504
    for (prefix, suffix), picks in _PRODUCTION.items():
        for (batch, width), expected in zip(_SHAPES, picks, strict=True):
            plan = cs.choose_attention_strategy(prefix, suffix, suffix, batch * ceil(width / 5),
                                                8, 80, q_rows=batch * width)
            actual = plan.mode, plan.q_macro, plan.sk_p1, plan.sk_priv
            assert actual == expected, (prefix, suffix, batch, width)


def test_cascade_reexports():
    shared = set("""
        AttentionStrategy CascadeLaunchSpec CascadeSpanSpec _ceildiv _plane_spans _require_pos_int
        cascade_arena_fields cascade_attn_launches cascade_kernel_tg_bytes cascade_merge_spans
        cascade_p1_spans cascade_partial_bytes cascade_partial_elements cascade_partial_spans
        cascade_plane_bytes cascade_policy cascade_priv_spans cascade_private_attn_tiles
        cascade_split_launch_specs cascade_tg_bytes choose_attention_strategy effective_prefix_span
        spec_private_attn_row_tile validate_cascade_split cascade_launch_specs select_cascade_policy
        CASCADE_ALLOWED_SKS CASCADE_DEFAULT_SKS CASCADE_P1_CONC_MAX CASCADE_P1_CONC_SKS
        CASCADE_P1_PLANE_BASE CASCADE_PARTIAL_STRIDE CASCADE_PRIV_ALLOWED_SKS
        CASCADE_PRIV_DEFAULT_SKS CASCADE_PRIV_PLANE_BASE CASCADE_Q_MACROS CASCADE_SK_MAX
        CASCADE_TG_LIMIT_BYTES
    """.split())
    assert len(shared) == 38
    assert ca.SPEC_BUCKETS == cs.SPEC_BUCKETS == (16, 32, 64, 128)
    for name in shared:
        assert getattr(ca, name) is getattr(cs, name), name
    for node in ast.parse(inspect.getsource(ca)).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.name not in shared
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            assert not shared.intersection(n.id for n in ast.walk(node)
                                           if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))


def test_frame_interoperability():
    assert inkling.CoordinateFrame is frames.CoordinateFrame
    assert inkling.FramedTensor is frames.FramedTensor
    assert inkling.require_matching_frame is frames.require_matching_frame
    left = frames.FramedTensor("left", inkling.CoordinateFrame.HADAMARD_128, 128)
    right = inkling.FramedTensor("right", frames.CoordinateFrame.HADAMARD_128)
    assert inkling.require_matching_frame(left, right) is frames.CoordinateFrame.HADAMARD_128
    with pytest.raises(ValueError, match="incompatible coordinate frames"):
        frames.require_matching_frame(right, inkling.CoordinateFrame.STANDARD)


def test_cache_knee_reexport():
    assert detect_cache_knee is target.detect_cache_knee
    sweep = ((8 << 20, 4641), (64 << 20, 2107), (128 << 20, 1733),
             (192 << 20, 1264), (256 << 20, 915))
    assert detect_cache_knee(sweep) == 128 << 20
    assert detect_cache_knee(((1, 110), (2, 99), (3, 98))) is None


def _offline(platform=None, **options):
    defaults = dict(system="Linux", machine="", environ={}, runner=lambda argv: "",
                    read_text=lambda path: "", glob_paths=lambda pattern: [])
    return detect_hardware(platform, **(defaults | options))


def _denied(_):
    raise PermissionError("private exception payload")


def test_probe_permission_errors():
    result = _offline(runner=_denied, read_text=_denied, glob_paths=_denied,
                      environ={"CUDA_VISIBLE_DEVICES": "private device"})
    assert result.detection_failed
    assert result.diagnostics["errors"] == dict.fromkeys((
        "run.nvidia-smi", "run.amd-smi", "run.rocm-smi", "run.lscpu",
        "glob./sys/class/kfd/kfd/topology/nodes/*/properties", "glob./dev/accel*",
        "read./proc/cpuinfo", "read./proc/meminfo",
    ), "PermissionError")


def test_probe_failures_exclude_paths_and_command_output():
    def runner(argv):
        if argv[0] == "amd-smi":
            raise FileNotFoundError("private executable path")
        return subprocess.CompletedProcess(argv, 7, stdout="MI300X private stdout", stderr="private stderr")

    result = _offline("amd_rocm", runner=runner, glob_paths=lambda _: ["/private/node/properties"],
                      read_text=_denied)
    assert result.detection_failed
    assert result.diagnostics["errors"] == {
        "read.kfd.properties": "PermissionError",
        "run.amd-smi": "FileNotFoundError",
        "run.rocm-smi": "returncode:7",
    }


def test_successful_fallback_keeps_errors_out_of_fingerprint():
    def runner(argv):
        if argv[0] == "nvidia-smi":
            raise subprocess.TimeoutExpired("private command", 3)
        return ""

    env = {"TPU_ACCELERATOR_TYPE": "v5e-8", "TPU_CHIPS_PER_HOST_BOUNDS": "2,2,1"}
    clean = _offline(environ=env)
    fallback = _offline(environ=env, runner=runner)
    assert fallback.platform == clean.platform == "google_tpu"
    assert clean.diagnostics == {"chips_per_host": 4}
    assert fallback.diagnostics == {**clean.diagnostics, "errors": {"run.nvidia-smi": "TimeoutExpired"}}
    assert fallback.fingerprint and fallback.fingerprint == clean.fingerprint


def _python(code):
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[2],
                            env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


# A None entry short-circuits finders. Also run with the finder alone to
# catch attempted optional imports even if the caller handles ImportError.
@pytest.mark.parametrize("block", ['sys.modules["torch"] = None', ""])
def test_cuda_planning_without_torch(block):
    _python(f"""
from importlib.abc import MetaPathFinder
import sys

class Guard(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] == "torch" or fullname in (
            "selkie.backends.cuda_cute.open_decode", "selkie.backends.cuda_cute.paired_base"
        ):
            raise AssertionError(fullname)

sys.meta_path.insert(0, Guard())
{block}
import selkie.backends.cuda_cute.paired
from selkie.backends.cuda_cute.paired import child_plan, activity_intervals, graph_topology, abba
import selkie.backends.cuda_cute.torch_ops as torch_ops
from selkie.models import llama3_8b

plan, _ = child_plan(llama3_8b(codec="q4_g64"), 4)
assert graph_topology(plan)["max_width"] == 2
assert activity_intervals([(0, 2), (1, 3)])["active_us"] == 3
row = dict()
abba(row, lambda: 6, lambda: 3)
assert row["speedup"] == 2

assert "Partition" not in vars(torch_ops)
assert not hasattr(torch_ops, "nonexistent")
sys.modules["torch"] = None
for use in (lambda: torch_ops.Partition, lambda: torch_ops.tiled_ce(None, 1)):
    try:
        use()
    except ImportError as exc:
        assert exc.name == "torch"
    else:
        raise AssertionError("expected missing torch")
""")


def test_fuzzer_collection_without_torch():
    output = _python("""
import sys
import pytest

sys.modules["torch"] = None
raise SystemExit(pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider",
                              "selkie/tests/test_differential_fuzzer.py"]))
""")
    for test in ("test_cpu_kernels", "test_ane_mil", "test_inference_graph", "test_training_relu_at_kink",
                 "test_training_vjp_fuzz", "test_training_graph_fuzz", "test_training_rejects_wrong_gradient",
                 "test_attention_vjp"):
        assert f"::{test}" in output
