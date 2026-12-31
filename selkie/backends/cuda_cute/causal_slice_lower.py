"""Original-coordinate CUDA graph descriptors for causal row windows."""
from dataclasses import dataclass

import numpy as np

from ...contracts import require
from ...dsl import WorkWindow
from .emit import _source, arch_sm_number


@dataclass(frozen=True, slots=True)
class CudaWorkWindow:
    window: WorkWindow
    arch: str
    base_ptr: int
    bucket_m: int
    row_bytes: int
    copy_kind: str
    expert_mask: int | None

    def issue_group(self, expert: int, count: int) -> bool:
        """Uniform producer/consumer decision before reserving a barrier phase."""
        require(type(count) is int and count >= 0 and type(expert) is int and expert >= 0,
                "invalid expert metadata")
        return bool(count and self.window.mask and
                    (self.expert_mask is None or (self.expert_mask >> expert) & 1))

    def clipped_copy(self, row: int) -> tuple[int, int]:
        """Return byte offset and source size. Zero size fills the entire shared row."""
        if not (self.window.lo <= row < self.window.hi and self.window.mask >> row & 1):
            return 0, 0
        return row * self.row_bytes, self.row_bytes

    @property
    def tensor_map_range(self):
        """Offset and clipped extent in original rows. Pointer stays fixed at capture."""
        if self.copy_kind == "tma_zero_fill":
            return self.window.lo, self.window.hi - self.window.lo
        return None


def lower_cuda_work_window(window: WorkWindow, *, arch: str, bucket_m: int, row_bytes: int,
                           base_ptr: int, expert_mask: int | None = None) -> CudaWorkWindow:
    sm = arch_sm_number(arch)
    require(type(bucket_m) is int and bucket_m > 0 and 0 <= window.lo <= window.hi <= bucket_m
            and type(row_bytes) is int and row_bytes > 0 and type(base_ptr) is int and base_ptr > 0,
            "invalid CUDA bucket or pointer")
    if expert_mask is None:
        expert_mask = window.expert_mask or None
    require(expert_mask is None or type(expert_mask) is int and expert_mask >= 0,
            "invalid CUDA expert mask")
    # Tensor maps are admitted only for a single contiguous range. Holes need
    # row predicates, and unaligned edge loads fall back to checked copies.
    contiguous = window.mask == (1 << window.hi) - (1 << window.lo)
    aligned = (base_ptr | row_bytes) % 16 == 0
    if sm >= 90 and contiguous and aligned and window.mask:
        kind = "tma_zero_fill"
    elif sm >= 80 and aligned:
        kind = "cp_async_zero_fill"
    else:
        kind = "checked_zero_fill"
    return CudaWorkWindow(window, arch, base_ptr, bucket_m, row_bytes, kind, expert_mask)


@dataclass(frozen=True, slots=True)
class CudaCausalGuard:
    """Launch metadata for one block per original row, including masked rows."""
    op_id: str
    arch: str
    copy_kind: str
    kernel_name: str
    lo: int
    hi: int
    bucket_m: int
    row_bytes: int
    row_mask_u64: int
    expert_mask: int | None
    tensor_map_range: tuple[int, int] | None
    grid: tuple[int, int, int]
    threads: tuple[int, int, int]
    shared_bytes: int

    def active_rows(self) -> tuple[int, ...]:
        return tuple(r for r in range(self.lo, self.hi) if self.row_mask_u64 >> r & 1)

    def zero_fill_reference(self, src: np.ndarray) -> np.ndarray:
        """Preserve the raw bytes of active rows without reading inactive data."""
        require(isinstance(src, np.ndarray) and src.flags.c_contiguous and not src.dtype.hasobject
                and src.nbytes == self.bucket_m * self.row_bytes,
                "expected a contiguous byte-viewable CUDA bucket of the exact size")
        rows = src.reshape(-1).view(np.uint8).reshape(self.bucket_m, self.row_bytes)
        dst = np.zeros(rows.shape, dtype=np.uint8)
        for r in self.active_rows():
            dst[r] = rows[r]
        return dst

    def copy_kind_id(self) -> int:
        return ("checked_zero_fill", "cp_async_zero_fill", "tma_zero_fill").index(self.copy_kind)

    @property
    def executed_copy_mechanism(self) -> str:
        return ("checked_scalar", "cp_async_staged", "cp_async_staged_contiguous")[self.copy_kind_id()]

    @property
    def tensor_map_eligible(self) -> bool:
        return self.tensor_map_range is not None


def lower_cuda_causal_guard(window: WorkWindow, *, arch: str, bucket_m: int, row_bytes: int,
                            base_ptr: int = 4096, expert_mask: int | None = None) -> CudaCausalGuard:
    require(type(bucket_m) is int and 1 <= bucket_m <= 64 and 0 <= window.mask < 1 << bucket_m,
            "CUDA causal row mask must fit a bucket of 1 to 64 rows")
    lowered = lower_cuda_work_window(window, arch=arch, bucket_m=bucket_m, row_bytes=row_bytes,
                                     base_ptr=base_ptr, expert_mask=expert_mask)
    require(row_bytes < 1 << 32, "CUDA causal row_bytes must fit uint32")
    kind = lowered.copy_kind
    return CudaCausalGuard(
        op_id=window.op_id, arch=arch, copy_kind=kind, kernel_name=f"selkie_causal_{kind}",
        lo=window.lo, hi=window.hi, bucket_m=bucket_m, row_bytes=row_bytes,
        row_mask_u64=window.mask, expert_mask=lowered.expert_mask,
        tensor_map_range=lowered.tensor_map_range, grid=(bucket_m, 1, 1), threads=(128, 1, 1),
        shared_bytes=0 if kind == "checked_zero_fill" else 4096,
    )


_CAUSAL_ZERO_FILL = r"""
static inline __host__ __device__ uint64_t selkie_causal_prefix(uint32_t end) {
    return end >= 64 ? ~uint64_t(0) : (uint64_t(1) << end) - 1;
}

static inline __host__ __device__ bool selkie_causal_aligned(
        const uint8_t* src, uint8_t* dst, uint32_t row_bytes) {
    return ((reinterpret_cast<size_t>(src) | reinterpret_cast<size_t>(dst) | row_bytes) & 15u) == 0;
}

static inline __device__ bool selkie_causal_active(
        uint32_t row, uint32_t lo, uint32_t hi, uint64_t row_mask) {
    return lo <= row && row < hi && ((row_mask >> row) & 1u);
}

static inline __device__ void selkie_causal_checked_row(
        const uint8_t* src, uint8_t* dst, uint32_t row, uint32_t row_bytes, bool active) {
    const size_t base = size_t(row) * row_bytes;
    for (size_t off = threadIdx.x; off < row_bytes; off += blockDim.x)
        dst[base + off] = active ? src[base + off] : 0;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void selkie_causal_staged_row(
        const uint8_t* src, uint8_t* dst, uint32_t row, uint32_t row_bytes, bool active) {
    __shared__ __align__(16) uint8_t stage[4096];
    for (size_t chunk = 0; chunk < row_bytes; chunk += 4096) {
        const uint32_t count = row_bytes - chunk < 4096 ? row_bytes - chunk : 4096;
        for (uint32_t off = threadIdx.x * 16; off < count; off += blockDim.x * 16) {
            uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(stage + off));
            uint32_t src_sz = active ? 16u : 0u;
            const uint8_t* gptr = src + (active ? (size_t(row) * row_bytes + chunk + off) : 0u);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(smem_addr), "l"(gptr), "r"(src_sz) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        uint4* out = reinterpret_cast<uint4*>(dst + size_t(row) * row_bytes + chunk);
        for (uint32_t i = threadIdx.x; i < count / 16; i += blockDim.x)
            out[i] = reinterpret_cast<const uint4*>(stage)[i];
        __syncthreads();
    }
}
#endif

extern "C" __global__ void selkie_causal_checked_zero_fill(
        const uint8_t* src, uint8_t* dst, uint32_t bucket_m, uint32_t row_bytes,
        uint32_t lo, uint32_t hi, uint64_t row_mask) {
    const uint32_t row = blockIdx.x;
    if (row >= bucket_m || row >= 64) return;
    @wait
    selkie_causal_checked_row(src, dst, row, row_bytes, selkie_causal_active(row, lo, hi, row_mask));
    @trigger
}

extern "C" __global__ void selkie_causal_cp_async_zero_fill(
        const uint8_t* src, uint8_t* dst, uint32_t bucket_m, uint32_t row_bytes,
        uint32_t lo, uint32_t hi, uint64_t row_mask) {
    const uint32_t row = blockIdx.x;
    if (row >= bucket_m || row >= 64) return;
    const bool active = selkie_causal_active(row, lo, hi, row_mask);
    @wait
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (selkie_causal_aligned(src, dst, row_bytes))
        selkie_causal_staged_row(src, dst, row, row_bytes, active);
    else
#endif
        selkie_causal_checked_row(src, dst, row, row_bytes, active);
    @trigger
}

// Certify the contiguous tensor-map range using the same byte staging path.
extern "C" __global__ void selkie_causal_tma_zero_fill(
        const uint8_t* src, uint8_t* dst, uint32_t bucket_m, uint32_t row_bytes,
        uint32_t lo, uint32_t hi, uint64_t row_mask) {
    const uint32_t row = blockIdx.x;
    if (row >= bucket_m || row >= 64) return;
    @wait
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint64_t range = selkie_causal_prefix(hi) ^ selkie_causal_prefix(lo);
    if (lo < hi && hi <= bucket_m && row_mask == range && selkie_causal_aligned(src, dst, row_bytes))
        selkie_causal_staged_row(src, dst, row, row_bytes, lo <= row && row < hi);
    else
#endif
        selkie_causal_checked_row(src, dst, row, row_bytes, selkie_causal_active(row, lo, hi, row_mask));
    @trigger
}

#if !defined(__CUDACC_RTC__)
extern "C" void* selkie_causal_kernel_address(int copy_kind_id) {
    constexpr int sm = @target_sm;
    if (copy_kind_id == 0) return reinterpret_cast<void*>(selkie_causal_checked_zero_fill);
    if (copy_kind_id == 1 && sm >= 80) return reinterpret_cast<void*>(selkie_causal_cp_async_zero_fill);
    if (copy_kind_id == 2 && sm >= 90) return reinterpret_cast<void*>(selkie_causal_tma_zero_fill);
    return nullptr;
}

extern "C" int selkie_cert_causal_zero_fill(
        const uint8_t* src, uint8_t* dst, uint32_t bucket_m, uint32_t row_bytes,
        uint32_t lo, uint32_t hi, uint64_t row_mask, int copy_kind_id, cudaStream_t stream) {
    if (!src || !dst || !bucket_m || bucket_m > 64 || !row_bytes || lo > hi || hi > bucket_m ||
        copy_kind_id < 0 || copy_kind_id > 2) return cudaErrorInvalidValue;
    const uint64_t range = selkie_causal_prefix(hi) ^ selkie_causal_prefix(lo);
    if ((row_mask & ~range) || (copy_kind_id == 2 && (!row_mask || row_mask != range)))
        return cudaErrorInvalidValue;
    if (copy_kind_id != 0) {
        if (!selkie_causal_aligned(src, dst, row_bytes)) return cudaErrorInvalidValue;
        int device, major;
        cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess) return status;
        status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
        if (status != cudaSuccess) return status;
        if (major < (copy_kind_id == 2 ? 9 : 8)) return cudaErrorNotSupported;
    }
    if (copy_kind_id == 0)
        selkie_causal_checked_zero_fill<<<dim3(bucket_m), dim3(128), 0, stream>>>(
            src, dst, bucket_m, row_bytes, lo, hi, row_mask);
    else if (copy_kind_id == 1)
        selkie_causal_cp_async_zero_fill<<<dim3(bucket_m), dim3(128), 0, stream>>>(
            src, dst, bucket_m, row_bytes, lo, hi, row_mask);
    else
        selkie_causal_tma_zero_fill<<<dim3(bucket_m), dim3(128), 0, stream>>>(
            src, dst, bucket_m, row_bytes, lo, hi, row_mask);
    return cudaGetLastError();
}
#endif
"""


def emit_causal_zero_fill_kernels(arch: str, *, pdl_overlap: bool = False) -> str:
    """Emit the CUDA ops header, guarded kernels and host certification entry point."""
    require(type(pdl_overlap) is bool, "pdl_overlap must be a boolean")
    body = _CAUSAL_ZERO_FILL.replace("@target_sm", str(arch_sm_number(arch)))
    return _source(arch, pdl_overlap, body)
