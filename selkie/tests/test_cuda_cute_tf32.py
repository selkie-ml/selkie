"""CPU ABI, precision policy and optimizer roundoff checks for native cuBLAS."""
import ctypes as ct
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.autodiff import _PE6_COEFFS
from selkie.backends.cuda_cute import products as driver


@pytest.mark.parametrize("ta,tb",[(False,False),(False,True),(True,False),(True,True)])
def test_tf32_raw_product(ta,tb):
    calls = []
    def record(*args):
        calls.append(args)
        return 0
    lib = driver._bind_products(SimpleNamespace(cublasGemmStridedBatchedEx=record,
                                                 cublasSgemmStridedBatched=lambda *args: 1))
    # Strides deliberately exceed 32 bits. No allocation or GPU is involved.
    m,n,k = 65536,131072,262144
    assert driver._product(lib,9,4,1,2,3,m,n,k,ta,tb,.25,-.5,True)=='fast_tf32'
    args, = calls
    assert len(args)==len(record.argtypes)==23
    assert args[:6]==(9,int(tb),int(ta),n,m,k)
    assert args[6]._obj.value==.25 and args[15]._obj.value==-.5
    assert args[7:10]==(2,0,k if tb else n)
    assert args[11:14]==(1,0,m if ta else k)
    assert args[16:19]==(3,0,n)
    assert args[20:]==(4,77,-1)
    for index,stride in ((10,n*k),(14,m*k),(19,m*n)):
        assert record.argtypes[index] is ct.c_longlong and args[index].value==stride


@pytest.mark.parametrize("rc",[None,8,15,7])
def test_tf32_only_falls_back_on_unsupported(rc):
    calls = []
    lib = SimpleNamespace(cublasSgemmStridedBatched=lambda *args:calls.append(args) or 0)
    if rc is not None:
        lib.cublasGemmStridedBatchedEx = lambda *args:rc
    args = (lib,9,2,1,2,3,512,128,384,True,False,1.,0.,True)
    if rc==7:
        with pytest.raises(RuntimeError,match='status 7'):
            driver._product(*args)
        assert not calls
    else:
        assert driver._product(*args)=='fallback_fp32'
        assert len(calls)==1 and calls[0][:6]==(9,0,1,128,512,384)


def test_tf32_preserves_discrete_decisions_and_narrow_projections():
    fast = driver._tf32_eligible
    assert fast('opt_pe6_adam',128,256,512,256)
    assert fast('vector_norm_act',8,8192,64,512)
    assert fast('ce_loss',32,1024,512,128)
    assert not fast('attention',1,8192,12,768)
    assert not fast('attention',8,2048,128,64)
    assert not fast('vector_norm_act',1,8192,128,512)
    assert not fast('vector_norm_act',1,8192,64,128)


@pytest.mark.parametrize('rank',[1,16,128])
def test_pe6_tf32_input_rounding(rank):
    rng = np.random.default_rng(42)
    x = rng.standard_normal((128,rank),dtype='f') @ rng.standard_normal((rank,384),dtype='f')
    def tf(a):
        # FP32 operands with a TF32 mantissa, round to nearest, ties away.
        return ((a.view(np.uint32)+np.uint32(4096))&np.uint32(0xffffe000)).view(np.float32)
    def direction(mm):
        z = x/(1.01*np.linalg.norm(x)+1.e-7)
        for a,b,c in _PE6_COEFFS:
            gram = mm(z,z.T)
            z = a*z+mm(b*gram+c*mm(gram,gram),z)
        return z
    ref = direction(np.matmul)
    got = direction(lambda a,b:tf(a)@tf(b))
    assert np.isfinite(got).all() and np.abs(got-ref).max()<.002


@pytest.mark.parametrize('fp8,error,ok',[(False,.0009,True),(False,.0011,False),
                                         (True,.0036,True),(True,.011,False)])
def test_precision_specific_loss_gate(fp8,error,ok):
    row = {}
    if ok:
        driver.check_loss_parity(row, 1.+error, 1., fp8=fp8)
    else:
        with pytest.raises(ValueError,match='training loss parity failed'):
            driver.check_loss_parity(row, 1.+error, 1., fp8=fp8)
    assert row['within_2e_3']==(error<=.002)
    assert row['max_abs_err_limit']==(.01 if fp8 else .001)


def test_fp32_control_stops_before_reverse(monkeypatch):
    calls = []
    loss = object()
    program = SimpleNamespace(loss=loss,cmd=[((),),((loss,),),((),)])
    monkeypatch.setattr(driver,'_product',lambda *args:calls.append(args))
    products = [('forward',driver._product,(7,True)),('loss',calls.append,('loss',)),
                ('backward',calls.append,('backward',))]
    driver._fp32_forward(program,products)
    assert calls==[(7,False),'loss']
    assert products[0][-1]==(7,True)
