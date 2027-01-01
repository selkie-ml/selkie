"""Lower trusted Metal kernels into immutable region descriptors."""
from __future__ import annotations

import re
from dataclasses import dataclass

_METAL_TYPES = dict(bool_="bool", int8="char", uint8="uchar", uint32="uint",
                    int32="int", float32="float", bfloat16="bfloat")
_POSITIONS = ("thread_position_in_grid", "thread_position_in_threadgroup",
              "threadgroup_position_in_grid", "threads_per_threadgroup")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Launch:
    name: str
    header: str
    body: str
    inputs: dict[str, str]
    outputs: dict[str, str]
    grid: tuple[int, int, int]
    threads: int

    def emit(self, specs, indices, edges):
        args, bindings = [], []

        def bind(arg, key, writable=False, edge=False):
            dtype = "uchar" if edge else _METAL_TYPES[specs[key][1]]
            qualifier = "device" if writable else "device const"
            args.append(f"{qualifier} {dtype}* {arg} [[buffer({len(bindings)})]]")
            bindings.append(indices[key])

        for arg, key in self.inputs.items():
            bind(arg, key)
        dependencies = []
        for i, key in enumerate(edges):
            # Register the previous writer as a dependency even if its value is not
            # used by the arithmetic. A byte is safe for short and offset views.
            arg = f"region_edge{i}"
            bind(arg, key, edge=True)
            dependencies.append(
                f"if (all(thread_position_in_grid == uint3(0))) "
                f"(void)reinterpret_cast<device const volatile uchar*>({arg})[0];\n"
            )
        nreads = len(bindings)
        for arg, key in self.outputs.items():
            bind(arg, key, writable=True)
        args.extend(f"uint3 {key} [[{key}]]" for key in _POSITIONS)
        name = "selkie_" + self.name
        source = (self.header + f"\nkernel void {name}(\n    " + ",\n    ".join(args)
                  + ") {\n" + "".join(dependencies) + self.body + "\n}\n")
        _check(len(bindings) <= 30 and re.findall(r"\[\[buffer\((\d+)\)\]\]", source)
               == list(map(str, range(len(bindings)))), f"invalid buffer ABI for {name}")
        return name, source, self.grid, (self.threads, 1, 1), tuple(bindings), nreads


class RegionBuilder:
    """Describe single-writer arrays and epochs of independent launches.

    Inputs map shader argument names to existing tensor names. Outputs map
    argument names to (new name, shape, dtype). Only kept outputs escape the
    primitive, in declaration order. Unkept arrays live on the encoder.
    """

    def __init__(self):
        self.specs = {}
        self.external = []
        self.kept = set()
        self.ops = []
        self.epochs = []

    def _declare(self, name, shape, dtype):
        shape = tuple(shape)
        _check(isinstance(name, str) and name and name not in self.specs,
               f"invalid or duplicate tensor {name}")
        _check(dtype in _METAL_TYPES and all(type(n) is int and 0 < n < 2**31 for n in shape),
               f"invalid shape or dtype for {name}")
        self.specs[name] = shape, dtype

    def input(self, name, shape, dtype):
        self._declare(name, shape, dtype)
        self.external.append(name)
        return name

    def add(self, name, header, body, inputs, outputs, grid, threads, *, keep=True):
        """Return a launch index. Set keep=False or supply kept output argument names."""
        grid = tuple(grid)
        _check(len(grid) == 3 and all(type(n) is int and 0 < n < 2**31 for n in grid)
               and type(threads) is int and 0 < threads <= 1024 and grid[0] % threads == 0,
               f"invalid dispatch for {name}")
        args = inputs.keys() | outputs.keys()
        _check(re.fullmatch(r"\w+", name, re.ASCII) and outputs
               and not inputs.keys() & outputs.keys() and args.isdisjoint(_POSITIONS)
               and all(re.fullmatch(r"[A-Za-z_]\w*", arg, re.ASCII)
                       and not arg.startswith("region_edge") for arg in args)
               and set(inputs.values()) <= self.specs.keys(), f"invalid bindings for {name}")
        kept = outputs.keys() if keep is True else set(keep or ())
        _check(kept <= outputs.keys(), f"unknown kept output for {name}")
        mapped = {}
        for arg, (key, shape, dtype) in outputs.items():
            self._declare(key, shape, dtype)
            mapped[arg] = key
            if arg in kept:
                self.kept.add(key)
        self.ops.append(Launch(name, header, body, dict(inputs), mapped, grid, threads))
        return len(self.ops) - 1

    def epoch(self, *indices, scope=False):
        _check(indices and all(type(i) is int and 0 <= i < len(self.ops) for i in indices),
               "empty epoch or invalid launch index")
        self.epochs.append((scope or len(indices) > 1, indices))

    def lower(self, mode="concurrent"):
        """Return immutable descriptors. Both modes use identical shader sources."""
        _check(mode in ("serial", "concurrent") and self.external and self.kept,
               "invalid region mode or missing region I/O")
        _check(sorted(i for _, group in self.epochs for i in group) == list(range(len(self.ops))),
               "incomplete or duplicate launch schedule")
        ready = set(self.external)
        names = self.external + [k for k in self.specs if k not in ready]
        indices = {k: i for i, k in enumerate(names)}
        specs = tuple((k, *self.specs[k], k in self.kept) for k in names)
        launches, epochs, previous = [], [], []
        for scope, group in self.epochs:
            ids, produced = [], []
            for i in group:
                op = self.ops[i]
                reads = set(op.inputs.values())
                _check(reads <= ready, f"uninitialized or unordered sibling read in {op.name}")
                # The scope destructor alone does not join all previous writers.
                edges = [keys[0] for keys in previous if reads.isdisjoint(keys)]
                if produced:
                    # In serial mode consume the previous sibling. In concurrent
                    # mode use a read-only input so the launches remain independent.
                    edges.append(produced[-1][0] if mode == "serial" else self.external[0])
                ids.append(len(launches))
                launches.append(op.emit(self.specs, indices, edges))
                produced.append(tuple(op.outputs.values()))
            previous = produced
            ready.update(k for keys in produced for k in keys)
            if mode == "serial":
                epochs.extend((False, (i,)) for i in ids)
            else:
                epochs.append((scope, tuple(ids)))
        return specs, tuple(launches), tuple(epochs)
