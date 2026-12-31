"""Specialize the producer and consumer from one verified row-peak edge."""
from dataclasses import dataclass
from math import isfinite

from ..carriers import DeferredCarrier, FactorizedTensor, MapValue, SliceDep
from ..contracts import OrderPolicy, require
from ..ir import TensorSpec


@dataclass(frozen=True, slots=True)
class CarrierCosts:
    """Additional evidence for a performance decision, in bytes and microseconds."""
    cores: int
    producer_saving_us: float
    repeated_us: float
    carrier_bytes: int
    eager_bytes: int
    hot_bytes: int = 0
    cold_win: float = 0.0

    def verify(self, consumer_grid, producer_grid, live_bytes):
        require(all(type(n) is int and n > 0 for n in (self.cores, self.carrier_bytes, self.eager_bytes))
                and type(self.hot_bytes) is int and self.hot_bytes >= 0
                and all(type(n) in (float, int) and isfinite(n) for n in
                        (self.producer_saving_us, self.repeated_us, self.cold_win)), "invalid carrier costs")
        require(consumer_grid >= producer_grid and 2 * consumer_grid >= self.cores,
                "G1 insufficient consumer parallelism")
        require(self.carrier_bytes <= 2 * self.eager_bytes and self.producer_saving_us > 0
                and 0 <= self.repeated_us <= 0.5 * self.producer_saving_us,
                "G2 repeated consumer work exceeds the deferral budget")
        require(live_bytes + self.hot_bytes <= 16 * 2**20 or self.cold_win >= 0.05,
                "G4 large carrier needs a cold-memory win")


@dataclass(frozen=True, slots=True)
class CarrierPair:
    logical: FactorizedTensor
    producer_grid: tuple[int, int, int]
    producer_outputs: tuple[TensorSpec, ...]
    reads: tuple[SliceDep, ...]

    @property
    def consumer_inputs(self):
        return self.producer_outputs


def specialize_carrier_pair(carrier: DeferredCarrier, *, n_pan: int, consumer_planes: int = 1,
                            costs: CarrierCosts | None = None) -> CarrierPair:
    """Derive both sides of a single-SIMD fold. Cost selection is optional for ABI checks."""
    require(type(carrier) is DeferredCarrier and carrier.monoid == "max_abs_bits"
            and carrier.order is OrderPolicy.EXACT, "deferred quantization requires exact max_abs_bits")
    require(type(n_pan) is int and 1 <= n_pan <= 128
            and type(consumer_planes) is int and consumer_planes == 1,
            "G2 single-SIMD fold requires at most 128 panels and one consumer plane")
    m, k, width = carrier.rows, carrier.channels, carrier.partial_width
    require(width <= 32, "G3 partial width exceeds one SIMD group")
    require(width <= k // (128 if carrier.rot128 else 32), "not enough aligned producer stripes")
    live_bytes = 4 * m * (k + width)
    if costs is None:
        require(live_bytes <= 16 * 2**20, "G4 large carrier needs cold-memory evidence")
    else:
        require(type(costs) is CarrierCosts, "invalid carrier cost evidence")
        costs.verify(n_pan * len(carrier.slices), m * width, live_bytes)

    # The producer owns the complete rotation. Each consumer reads its own
    # channel interval, but the backward path through scale needs the whole row.
    rot = TensorSpec("rot", "float32", (m, k), space="device")
    peaks = TensorSpec("peaks", "uint32", (m, width), space="device")
    definitions = (carrier.reduction, MapValue(("dst", "scales"), "quantize_i8", ("rot", "peak")))
    source = rot
    if carrier.rot128:
        source = TensorSpec("rounded", "bfloat16", (m, k), space="device")
        definitions = (MapValue(("rot",), "rotate128", ("rounded",)), *definitions)
    logical = FactorizedTensor((source,), definitions, (
        TensorSpec("dst", "int8", (1, m, k), space="device"),
        TensorSpec("scales", "float32", (1, m), space="device")))
    all_peaks = tuple(range(width))
    reads = tuple(SliceDep(s.start, s.stop, all_peaks) for s in carrier.slices)
    return CarrierPair(logical, (m, width, 1), (rot, peaks), reads)
