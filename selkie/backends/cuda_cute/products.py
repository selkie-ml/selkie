"""Row-major strided products with optional TF32 and FP32 parity replay."""
import ctypes as ct

from .cert_parity import _bind, _call

P = ct.c_void_p
CUDA_R_32F = 0
CUBLAS_COMPUTE_32F_FAST_TF32 = 77
CUBLAS_GEMM_DEFAULT = -1
CUBLAS_STATUS_ARCH_MISMATCH = 8
CUBLAS_STATUS_NOT_SUPPORTED = 15


def _bind_products(lib):
    # cuBLAS 13 cublas_api.h: regular int dimensions, long long element
    # strides, and host scalar pointers for the default pointer mode.
    i, stride = ct.c_int, ct.c_longlong
    common = (P,i,i,i,i,i,P)
    _bind(lib.cublasSgemmStridedBatched,*common,P,i,stride,P,i,stride,P,P,i,stride,i)
    if hasattr(lib,'cublasGemmStridedBatchedEx'):
        _bind(lib.cublasGemmStridedBatchedEx,*common,P,i,i,stride,P,i,i,stride,
              P,P,i,i,stride,i,i,i)
    return lib


def _tf32_eligible(family,batch,m,n,k):
    # Keep narrow attention and routing projections
    # in FP32 in every transpose orientation, including their adjoints.
    if min(m,n,k)<32 or (m|n|k)%8:
        return False
    if family=='attention' and min(m,n,k)<256:
        return False
    if family=='vector_norm_act' and batch==1 and 128 in (m,n,k):
        return False
    return True


def _product(lib,handle,batch,x,w,y,m,n,k,ta,tb,alpha,beta,fast=False):
    # Column-major Y^T = op(W)^T op(X)^T. Pointers remain row-major.
    a,b = ct.c_float(alpha),ct.c_float(beta)
    ex = getattr(lib,'cublasGemmStridedBatchedEx',None) if fast else None
    if ex is not None:
        rc = ex(handle,int(tb),int(ta),n,m,k,ct.byref(a),
                w,CUDA_R_32F,k if tb else n,ct.c_longlong(n*k),
                x,CUDA_R_32F,m if ta else k,ct.c_longlong(m*k),
                ct.byref(b),y,CUDA_R_32F,n,ct.c_longlong(m*n),batch,
                CUBLAS_COMPUTE_32F_FAST_TF32,CUBLAS_GEMM_DEFAULT)
        if not rc:
            return 'fast_tf32'
        if rc not in (CUBLAS_STATUS_ARCH_MISMATCH,CUBLAS_STATUS_NOT_SUPPORTED):
            raise RuntimeError(f'cublasGemmStridedBatchedEx failed with status {rc}')
    _call(lib.cublasSgemmStridedBatched,handle,int(tb),int(ta),n,m,k,ct.byref(a),
          w,k if tb else n,ct.c_longlong(n*k),x,m if ta else k,ct.c_longlong(m*k),
          ct.byref(b),y,n,ct.c_longlong(m*n),batch)
    return 'fallback_fp32' if fast else 'fp32'


def _fp32_forward(program,prepared):
    """Untimed control. Keep the codec and all other kernels identical."""
    for command,(_,fn,args) in zip(program.cmd,prepared,strict=True):
        if fn is _product:
            args = (*args[:-1],False)
        fn(*args)
        # The final scalar map writes the loss exactly once, before reverse.
        if any(x is program.loss for x in command[-1]):
            return
    raise ValueError('missing loss writer')


def check_loss_parity(row, loss, reference, *, fp8=False):
    error = abs(loss - reference)
    limit = .01 if fp8 else .001
    row.update(within_2e_3=error <= .002, max_abs_err_limit=limit, loss_error=error)
    if not error <= limit:
        raise ValueError("training loss parity failed")
