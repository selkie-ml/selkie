"""Mosaic bit operations and offline verification of production Pallas calls."""
from functools import partial
from inspect import signature
from math import prod

import jax
from jax import export, lax
from jax.experimental import pallas as pl
from jax.extend import core
import jax.numpy as jnp
import numpy as np


def swar_e4m3fn_decode_jax(codes):
    """Expand E4M3FN lanes to FP32, including the sign of zero and NaN."""
    word = jnp.asarray(codes, jnp.uint32)
    sign = (word & jnp.uint32(128)) << jnp.uint32(24)
    mag = word & jnp.uint32(127)
    normal = (mag + jnp.uint32(120 << 3)) << jnp.uint32(20)
    # For subnormals (mag in 0..7): normal bitcasts to 2^-7 + mag*2^-10,
    # so 2*f - 2^-6 == mag*2^-9 exactly in one VPU FMA (0 ULP across all 256 bytes).
    f = lax.bitcast_convert_type(normal, jnp.float32)
    sub = jnp.float32(2.0) * f - jnp.float32(2.0 ** -6)
    bits = jnp.where(mag < jnp.uint32(8), lax.bitcast_convert_type(sub, jnp.uint32), normal)
    bits = jnp.where(mag == jnp.uint32(127), jnp.uint32(0x7fc00000), bits)
    return lax.bitcast_convert_type(bits | sign, jnp.float32)


def tile_size(arch):
    if arch not in ("v6e", "v5e"):
        raise ValueError("expected v6e or v5e")
    return 256 if arch == "v6e" else 128


def _bodies(graph):
    body = getattr(graph, "jaxpr", graph)
    yield body
    for eq in body.eqns:
        for sub in jax.tree.leaves(eq.params):
            if isinstance(sub, (core.Jaxpr, core.ClosedJaxpr)):
                yield from _bodies(sub)


def _check_math(body):
    """Track zero and predicate resets through casts, broadcasts and where."""
    constants, masks, products, predicates = {}, {}, {}, {}

    def constant(x):
        if isinstance(x, core.Literal):
            return x.val if np.ndim(x.val) == 0 else None
        return constants.get(x)

    def finite(x):
        if isinstance(x, core.Literal):
            return np.isfinite(x.val).all()
        return x in masks or x in constants

    def key(x):
        if isinstance(x, core.Literal):
            return x.aval.dtype, np.asarray(x.val).tobytes()
        return predicates.get(x, x)

    for eq in body.eqns:
        op, args = eq.primitive.name, eq.invars
        name = eq.params.get("name")
        if op.split(".")[-1] == "roll" or name in ("_roll_static", "_roll_dynamic"):
            if np.dtype(args[0].aval.dtype).itemsize < 4:
                raise ValueError("Mosaic roll requires a 32-bit operand")
        select = len(args) == 3 and (op == "select_n" or name == "_where")
        positive = 2 if op == "select_n" else 1
        for i, arg in enumerate(args):
            if isinstance(arg, core.Var) and arg in products:
                if not (select and i and products[arg] == (key(args[0]), i == positive)):
                    raise ValueError("unguarded 0 * NaN or predicate reset")
        if not eq.outvars:
            continue
        out = eq.outvars[0]
        if op in ("lt", "le", "gt", "ge", "eq", "ne"):
            predicates[out] = (op, *map(key, args))
        if op == "transpose" and out.aval.dtype == np.bool_:
            predicates[out] = ("transpose", eq.params["permutation"], key(args[0]))
        if op in ("convert_element_type", "broadcast_in_dim", "reshape", "squeeze", "transpose"):
            x = args[0]
            if constant(x) in (0, 1):
                constants[out] = constant(x)
            elif isinstance(x, core.Var):
                if x.aval.dtype == np.bool_:
                    masks[out] = (key(x), True)
                elif x in masks:
                    masks[out] = masks[x]
                if op == "transpose" and out in masks:
                    source, polarity = masks[out]
                    masks[out] = (("transpose", eq.params["permutation"], source), polarity)
        if select:
            for i in (1, 2):
                if constant(args[i]) == 1 and constant(args[3-i]) == 0:
                    masks[out] = (key(args[0]), i == positive)
        if op == "mul" and jnp.issubdtype(out.aval.dtype, jnp.floating):
            for x, y in (args, args[::-1]):
                mask = masks.get(x) if isinstance(x, core.Var) else None
                if (constant(x) == 0 or mask is not None) and not finite(y):
                    products[out] = mask
    if any(isinstance(x, core.Var) and x in products for x in body.outvars):
        raise ValueError("unguarded 0 * NaN or predicate reset returned from kernel")


def _tile_bytes(shape, dtype):
    if len(shape) >= 2:
        *leading, rows, lanes = shape
        shape = (*leading, (rows + 7) // 8 * 8, (lanes + 127) // 128 * 128)
    return prod(shape) * np.dtype(dtype).itemsize


def _check_grid(grid, mapping, block, semantics, output, *, disjoint_dma=False):
    """Check static block bounds and one parallel owner per output."""
    counts = tuple(n // b for n, b in zip(mapping.array_aval.shape, block))
    index = mapping.index_map_jaxpr
    parallel = [i for i, s in enumerate(semantics) if s != "arbitrary"]
    if index.effects or not all(isinstance(n, int) for n in grid.grid):
        # Data-dependent input bounds must be guaranteed by the caller.
        if output and not all(
            any(v is index.jaxpr.invars[i] and grid.grid[i] == n
                for v, n in zip(index.jaxpr.outvars, counts)) for i in parallel
        ):
            raise ValueError("cannot verify parallel ownership for dynamic grid")
        return

    def coords(*point):
        return jax.core.eval_jaxpr(index.jaxpr, index.consts, *point, *([None] * grid.num_index_operands))

    points = np.indices(grid.grid, dtype=np.int32).reshape(len(grid.grid), prod(grid.grid))
    indices = jax.vmap(coords, axis_size=prod(grid.grid))(*points)
    offsets = np.ravel_multi_index(tuple(map(np.asarray, indices)), counts, mode="raise")
    if output:
        unique, first, owner = np.unique(offsets, return_index=True, return_inverse=True)
        if len(unique) != prod(counts):
            raise ValueError("incomplete output grid")
        # A whole HBM ref may be shared when the kernel explicitly owns
        # disjoint DMA destinations within it. Keep checking grid coverage.
        if not disjoint_dma and any(np.any(points[i] != points[i, first[owner]]) for i in parallel):
            raise ValueError("parallel output write race")


def _launch(params, limit):
    grid = params["grid_mapping"]
    compiler = params.get("compiler_params")
    semantics = getattr(compiler, "dimension_semantics", None)
    semantics = ("parallel",) * len(grid.grid) if semantics is None else tuple(
        getattr(s, "value", s) for s in semantics)
    if (len(semantics) != len(grid.grid) or any(isinstance(n, int) and n <= 0 for n in grid.grid)
            or any(s not in ("parallel", "arbitrary", "core_parallel", "subcore_parallel")
                   for s in semantics)):
        raise ValueError("invalid grid dimensions")
    requested = getattr(compiler, "vmem_limit_bytes", None)
    if requested is not None:
        if not 0 < requested <= 48 << 20:
            raise ValueError("invalid compiler VMEM limit")
        limit = min(limit, requested)
    total = sum(_tile_bytes(s.shape, s.dtype) for s in grid.scratch_avals
                if str(s.memory_space) == "vmem")
    shapes = []
    for i, mapping in enumerate(grid.block_mappings):
        if any(not isinstance(b, (pl.Squeezed, pl.Blocked)) for b in mapping.block_shape):
            raise ValueError("unsupported BlockSpec indexing")
        block = tuple(1 if isinstance(b, pl.Squeezed) else b.block_size for b in mapping.block_shape)
        shape = mapping.array_aval.shape
        if (len(block) != len(shape) or len(block) < 2 or block[-2] % 8 or block[-1] % 128
                or any(n <= 0 or b <= 0 or n % b for n, b in zip(shape, block))):
            raise ValueError(f"expected divisible (8,128)-aligned BlockSpec, got {block} for {shape}")
        shapes.append(block)
        disjoint_dma = (mapping.block_aval.memory_space == pl.ANY and block == shape
                        and (params.get("metadata") or {}).get("disjoint_dma_output") == str(i-grid.num_inputs))
        _check_grid(grid, mapping, block, semantics, i >= grid.num_inputs, disjoint_dma=disjoint_dma)
        if mapping.block_aval.memory_space != pl.ANY:
            total += getattr(mapping.pipeline_mode, "buffer_count", 2) * _tile_bytes(
                block, mapping.array_aval.dtype)
    if not 0 < total < limit:
        raise ValueError(f"VMEM requires 0 < {total} < {limit} bytes")
    for body in _bodies(params["jaxpr"]):
        _check_math(body)
    return dict(bytes=total, limit_bytes=limit, block_shapes=tuple(shapes))


def audit_mosaic_jaxpr(fn, *example_args, vmem_limit_bytes=16 << 20):
    """Check each traced launch independently. Peak excludes compiler spills."""
    if type(vmem_limit_bytes) is not int or not 0 < vmem_limit_bytes <= 48 << 20:
        raise ValueError("expected positive VMEM limit up to 48 MiB")
    graph = jax.make_jaxpr(fn)(*example_args)
    launches = tuple(_launch(eq.params, vmem_limit_bytes)
                     for body in _bodies(graph) for eq in body.eqns
                     if eq.primitive.name == "pallas_call")
    if not launches:
        raise ValueError("expected at least one pallas_call")
    peak = max(launches, key=lambda row: row["bytes"])
    return dict(launches=len(launches), vmem_bytes=peak["bytes"], vmem=launches,
                vmem_limit_bytes=peak["limit_bytes"], sub32_rolls=0, unguarded_resets=0,
                block_shapes=tuple(b for row in launches for b in row["block_shapes"]))


def lower_to_tpu_mlir(fn, *example_args, tpu_arch="v6e", vmem_limit_bytes=16 << 20):
    """Export TPU StableHLO offline, selecting the requested kernel tiling."""
    tile_size(tpu_arch)
    if "arch" in signature(fn).parameters:
        fn = partial(fn, arch=tpu_arch)
    report = audit_mosaic_jaxpr(fn, *example_args, vmem_limit_bytes=vmem_limit_bytes)
    module = export.export(jax.jit(fn), platforms=("tpu",))(*example_args).mlir_module()
    if module.count("@tpu_custom_call") < report["launches"]:
        raise ValueError("missing TPU custom call for a Pallas launch")
    return module
