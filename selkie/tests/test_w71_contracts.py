"""Wave 71 A0 wire, admission, import and ownership regression tests."""
import ast
from dataclasses import FrozenInstanceError, replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from selkie import representation_contracts as c
from selkie.lower import launch_geometry as g

ROOT = Path(__file__).resolve().parents[2]

ERROR = c.ContractValidationError
DIGEST = "ab" * 32
MI300X = g.ChipletTopology(8, 4 << 20, 256 << 20, supports_domain_swizzle=True)
GEOM = g.LaunchGeometryV1(
    op_kind="dense_gemm", bm=64, bn=16, bk=64, split_k=1, split_kv=1,
    waves=4, cu_fill_fraction=0.75, domain_swizzle=False, swizzle_group=1,
    cache_policy=c.CachePolicy.DEFAULT, finite_certified=True, provenance_digest=DIGEST,
    arch="gfx942",
)
FUSION = g.FusionDecisionV1(
    fusion_id="moe", order_policy="EXACT", serial_drain_us=2.0, alpha_drain=1.727,
    intermediate_bytes=3_000_000, dram_bw_gbs=1500.0, reg_pressure_cost_us=1.0,
    provenance_digest="sha256:" + DIGEST,
)
DEQUANT = g.SubbyteDequantContractV1(
    quant_codec="q4_g64", bias_f16=-9.0, scale_f16=2185.0, provenance_digest=DIGEST,
)
MFMA = "mfma_16x16x16"
NT = c.CachePolicy.STREAM_CS_NT


@pytest.mark.parametrize("record", [MI300X, GEOM, replace(FUSION, delta_vgpr=-2), DEQUANT])
def test_wire(record):
    obj = record.to_dict()
    wire = g.strict_loads_json(g.canonical_json(obj))
    rebuilt = type(record).from_dict(wire)
    assert rebuilt == record and wire == obj
    assert rebuilt.canonical_digest() == record.canonical_digest() == c.digest_json(wire)
    with pytest.raises(FrozenInstanceError):
        setattr(record, next(iter(obj)), None)
    with pytest.raises(ERROR):
        type(record).from_dict(dict(obj, unknown=True))
    wire.pop(next(iter(wire)))
    with pytest.raises(ERROR):
        type(record).from_dict(wire)


@pytest.mark.parametrize("record", [GEOM, FUSION, DEQUANT])
def test_provenance(record):
    for digest in (DIGEST.upper(), DIGEST[:-1], "SHA256:" + DIGEST, DIGEST + "\n", None):
        with pytest.raises(ERROR):
            replace(record, provenance_digest=digest)
    replace(record, provenance_digest="sha256:" + DIGEST)


@pytest.mark.parametrize("changes", [
    dict(n_cache_domains=0), dict(domain_l2_bytes=0), dict(slc_bytes=-1),
    dict(wg_dispatch_chunk=0), dict(n_cache_domains=1), dict(supports_domain_swizzle=1),
])
def test_bad_topology(changes):
    with pytest.raises(ERROR):
        replace(MI300X, **changes)


@pytest.mark.parametrize("domains", [1, 2, 4, 8])
@pytest.mark.parametrize("chunk", [1, 2, 3, 8])
def test_xcd_bijection(domains, chunk):
    topology = g.ChipletTopology(domains, 1024, 0, chunk, domains > 1)
    for size in (*range(1, 66), 304, 512):
        mapped = [g.xcd_swizzle_index(i, size, topology) for i in range(size)]
        # Stable grouping by dispatch domain is a reference permutation even
        # when the last domain receives only part of a chunk.
        order = sorted(range(size), key=lambda i: (i // chunk) % domains)
        assert [mapped[i] for i in order] == list(range(size))


def test_xcd_disabled_and_grid_bounds():
    topology = replace(MI300X, supports_domain_swizzle=False)
    assert all(g.xcd_swizzle_index(i, 33, topology) == i for i in range(33))
    for index, size in ((-1, 8), (8, 8), (0, 0), (True, 1)):
        with pytest.raises(ERROR):
            g.xcd_swizzle_index(index, size, topology)


@pytest.mark.parametrize("experts,grouped,split", [(0, False, 2), (8, True, 1), (8, False, 1)])
def test_q4_link(experts, grouped, split):
    launch = c.canonical_q4_launch(m=64, n=4096, k=4096, bindings_digest=DIGEST,
                                   expert_count=experts, grouped=grouped, split_k=split)
    geom = replace(GEOM, op_kind="moe_grouped_gemm" if experts else "dense_gemm",
                   bm=launch.bm, bn=launch.bn, bk=launch.bk, split_k=launch.split_k,
                   q4_launch_key=launch.cache_key())
    assert geom.to_q4_launch_key_match(launch)
    geom.validate_q4_launch_match(launch)
    assert g.LaunchGeometryV1.from_dict(geom.to_dict()) == geom
    for changes in (
        dict(q4_launch_key="0" * 64), dict(q4_launch_key=None), dict(bm=geom.bm + 1),
        dict(bn=geom.bn + 1), dict(bk=geom.bk + 1), dict(split_k=geom.split_k + 1),
        dict(op_kind="dense_gemm" if experts else "moe_grouped_gemm"),
        dict(op_kind="flash_decode", q4_launch_key=None, split_k=1),
    ):
        mismatch = replace(geom, **changes)
        assert not mismatch.to_q4_launch_key_match(launch)
        with pytest.raises(ERROR):
            mismatch.validate_q4_launch_match(launch)


@pytest.mark.parametrize("changes", [
    dict(schema="v0"), dict(abi_version=2), dict(op_kind="other"), dict(atom_kind="other"),
    dict(bm=0), dict(bn=0), dict(bk=0), dict(split_k=0), dict(split_kv=0), dict(waves=0),
    dict(batch=0), dict(r_intra=0), dict(swizzle_group=0), dict(cu_fill_fraction=0),
    dict(cu_fill_fraction=1.1), dict(cu_fill_fraction=float("nan")), dict(finite_certified=1),
    dict(cache_policy="DEFAULT"), dict(q4_launch_key="sha256:" + DIGEST),
    dict(q4_launch_key=DIGEST.upper()), dict(op_kind="flash_decode", q4_launch_key=DIGEST),
    dict(op_kind="moe_grouped_gemm", atom_kind=MFMA, bm=8),
    dict(op_kind="moe_grouped_gemm", atom_kind=MFMA, bm=15),
    dict(cache_policy=NT, r_intra=2), dict(cache_policy=NT, r_intra=2, arch="generic"),
    dict(cache_policy=NT, batch=16), dict(cache_policy=NT, atom_kind=MFMA),
    dict(op_kind="flash_decode", split_k=2), dict(op_kind="flash_decode", split_kv=7),
    dict(op_kind="flash_decode", split_kv=6), dict(split_kv=2),
    dict(op_kind="moe_grouped_gemm", split_kv=2),
    dict(domain_swizzle=True, atom_kind="gemv", batch=1),
    dict(domain_swizzle=True, atom_kind="gemv", batch=4),
])
def test_geometry_rejections(changes):
    with pytest.raises(ERROR):
        replace(GEOM, **changes)


def test_geometry_admission():
    assert GEOM.to_dict()["cache_policy"] == "DEFAULT"
    assert GEOM.schema == "selkie.launch_geometry.v1" and GEOM.abi_version == 1
    for batch in (1, 4):
        replace(GEOM, atom_kind="gemv", batch=batch, cache_policy=NT)
    replace(GEOM, atom_kind=MFMA, bm=16, op_kind="moe_grouped_gemm")
    replace(GEOM, op_kind="flash_decode", split_kv=7, arch="sm100")
    for geom in (replace(GEOM, atom_kind=MFMA, batch=64, domain_swizzle=True),
                 replace(GEOM, op_kind="flash_decode", split_kv=8, domain_swizzle=True)):
        g.validate_launch_geometry(geom, topology=MI300X)
        with pytest.raises(ERROR):
            g.validate_launch_geometry(geom, topology=replace(MI300X, supports_domain_swizzle=False))


def test_dequant_endpoints():
    assert g.max_endpoint_magnitude(-9, 2186) == 32781
    assert not g.is_branchless_finite_admitted(-9, 2186)
    with pytest.raises(ERROR):
        replace(DEQUANT, scale_f16=2186.0)
    replace(DEQUANT, scale_f16=2186.0, admit_branchless_finite=False)
    assert g.max_endpoint_magnitude(-9, 2185) == 32766
    assert g.is_branchless_finite_admitted(-32768, 0)
    replace(DEQUANT, bias_f16=-32768.0, scale_f16=0.0)
    replace(DEQUANT, arch="sm100", extraction_kind="magic_bias")
    for invalid in (float("nan"), float("inf"), -float("inf")):
        for field in ("bias_f16", "scale_f16"):
            with pytest.raises(ERROR):
                replace(DEQUANT, **{field: invalid}, admit_branchless_finite=False)
            with pytest.raises(ERROR):
                g.max_endpoint_magnitude(**(dict(bias_f16=0, scale_f16=1) | {field: invalid}))


@pytest.mark.parametrize("changes", [
    dict(bias_f16=-32769.0), dict(extraction_kind="magic_bias"), dict(endpoint_limit=32769),
    dict(endpoint_limit=0), dict(endpoint_limit=32765), dict(bits=0), dict(bits=9),
    dict(bits=3), dict(q_max=14),
])
def test_dequant_rejections(changes):
    with pytest.raises(ERROR):
        replace(DEQUANT, **changes)


def test_fusion_pricing_and_order():
    with pytest.raises(ERROR):
        replace(FUSION, uses_fp32_atomic_add=True)
    replace(FUSION, order_policy="BOUNDED", uses_fp32_atomic_add=True)
    assert FUSION.drain_savings_us == 2 * 1.727
    assert FUSION.traffic_savings_us == 2
    assert FUSION.gross_savings_us == 2 * 1.727 + 2
    assert FUSION.net_savings_us == 2 * 1.727 + 2 - 1
    assert FUSION.should_fuse() and not FUSION.should_fuse(FUSION.net_savings_us)
    assert not replace(FUSION, alpha_drain=0, reg_pressure_cost_us=1.5).should_fuse()


@pytest.mark.parametrize("changes", [
    dict(serial_drain_us=-1), dict(alpha_drain=-1), dict(intermediate_bytes=-1),
    dict(dram_bw_gbs=0), dict(reg_pressure_cost_us=-1), dict(alpha_drain=float("inf")),
    dict(order_policy="FAST"), dict(delta_vgpr=True),
])
def test_fusion_rejections(changes):
    with pytest.raises(ERROR):
        replace(FUSION, **changes)


def run(*args):
    return subprocess.check_output([sys.executable, "-B", *args], cwd=ROOT, text=True)


def test_import_purity():
    allowed = {"selkie.representation_contracts", "selkie.insights_contracts"}
    for node in ast.walk(ast.parse(Path(g.__file__).read_text())):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0
            modules = [node.module]
        elif isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        else:
            continue
        for name in modules:
            assert name in allowed or name.partition(".")[0] in sys.stdlib_module_names


def test_doctor():
    report = json.loads(run("-m", "selkie", "doctor", "--json"))
    assert report["ok"]
    for name in ("Four-layer import order", "Acyclic imports", "Framework isolation",
                 "Backend SDK and module isolation"):
        assert report["checks"][name]["ok"]
