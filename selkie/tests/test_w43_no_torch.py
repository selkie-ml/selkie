"""Run imports and real host transfers in an isolated interpreter."""
import subprocess
import sys


def test_repack_without_tensor_library(tmp_path, monkeypatch):
    monkeypatch.setenv("SELKIE_CUDA_ADA_PANEL", "1")
    monkeypatch.setenv("SELKIE_CUDA_EXPERT_LANES", "1")
    subprocess.run([sys.executable, "-B", "-c", r"""
import sys
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] == "torch":
            hits.append(fullname)
            raise ImportError("torch blocked")

hits = []
sys.meta_path.insert(0, Block())
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from selkie.pack import BufferedStreamingArena
from selkie.weight_stream import WeightStream
from selkie.repack_cache import RepackCache, cache_key
from selkie.backends.cuda_cute import repack_q4 as cuda, sm103_kernels as sm, decode_helpers
from selkie.backends.metal4 import repack_q4 as metal
from selkie.backends.rocm_hip import repack_q4 as hip

root = Path(sys.argv[1])
path = root / "a.safetensors"
raw = b'{"x":{"dtype":"U8","shape":[64],"data_offsets":[0,64]}}'
path.write_bytes(len(raw).to_bytes(8,"little") + raw + bytes(64))
stream = WeightStream(path)
c = RepackCache(root / "cache")
key = cache_key({"header": stream.header_sha256})
c.put(key, {"header": stream.header_sha256}, (x for _, x, _ in stream.stream_tensor_chunks("x")))
assert c.get(key) == bytes(64)

q = np.zeros((128,32), "u4")
s = np.ones((128,4), "f2")
planes = q,s,-s
meta = np.zeros(s.shape, "u4")
for fn in (cuda.repack_sm89_col4, cuda.repack_sm103_mma_lane):
    fn(q, meta, device="cpu")
arena = BufferedStreamingArena()
metal.alias_apple_q4(*planes, arena=arena)
arena.seal()
hip.repack_gfx942_mfma16(*planes)
sm.pack_panel(planes)
sm.pack_mma_panel(planes)
sm.pack_expert_lanes((q.view("u1"),s,-s),128,256)
linear = NS(op=NS(value="Linear"), attrs={"codec":"q4_g64"}, weights=("w",))
weights = {"w": planes}
decode_helpers._prepare_q4(NS(ops=[linear]), weights, 1, (8,9))
assert len(weights["w"]) == 2
expert = NS(op=NS(value="GroupedMoE"), attrs=dict(codec="q4_g64", K=1, E=1, f=256),
            weights=("gate","down"))
weights = {}
for name, rows in (("gate",512), ("down",256)):
    scale = np.ones((rows,4),"f2")
    weights[name] = np.zeros((rows,128),"u1"), scale, -scale
decode_helpers._prepare_q4(NS(ops=[expert]), weights, 1, (10,3))
assert all(len(w) == 2 for w in weights.values())
assert not hits and "torch" not in sys.modules, hits
""", str(tmp_path)], check=True)
