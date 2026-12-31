"""Check reserved substrings without embedding restricted identifiers."""
import re
from bisect import bisect_left
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate

import numpy as np

# Index the full SHA-256 digests by a short hash of their first four bytes.
# Only candidate windows need a full digest comparison.
# Multiple entries can have the same prefix and length.
_RESERVED_TOKENS = frozenset({
    "53b5842161d9f4ba71fa08e207881cff946575f515cc67f8ef0b75f3f0c1267d",
})
_RESERVED = {
    ('3660315a', 13): (
        'd82649776c70482fca197e91aee1f66a8333cce013d5267a15c9a20becad2544',
    ),
    ('3660315a', 15): (
        '59b3a19e12a1d92aff2fb0b0829069893a9d26966b5074c8349e90323993c6f1',
    ),
    ('14f5a19b', 9): (
        '3a27e570dd63e528f4477338637bc8192a37a79ccf7bcfb77bab1567685634b3',
    ),
    ('8a685ce7', 9): (
        '4f9121cc39c57d8e5f5be0ec61848f3d8cf7e8dc959bd9c55425de4b604d2df9',
    ),
    ('4b168d88', 11): (
        'e2a44f58192d55edbde3e7b2c2e9e4bb471f78283eb65e25a670d5b0ea881ea1',
    ),
    ('1d25ab29', 8): (
        '3301300494984eda732600ce44fc7a61a8450d50f7dc4ce29b6df798062d1bb5',
    ),
    ('d93244e7', 11): (
        '3ad6cc8d417cbed5984d446cd4cd1dfa0d216880ffed424961d85ec9aeffb109',
    ),
    ('d93244e7', 12): (
        '58ed8fe51c47be7545f81987812a4080a4dab27bd45bd9ed25a7b167ab9ef4d6',
    ),
    ('6e37bb03', 17): (
        '8f89ef29e65f092dd8241444ac3c76a563349810dd0d64cd6aab63dd874eddc5',
    ),
    ('6e37bb03', 9): (
        '72a60936ae9f44f10cd572a3922a3977a38a5faabedd5919ea34019f1641a502',
    ),
    ('7c962656', 8): (
        '7304a74d421e693df34c6dd9b41de568087521f27f7843fc531b8de61fa34dd4',
    ),
    ('4084a32b', 10): (
        '88be8eeb09eec8ba1075a6971e8b139175fd7c80d22d569eda98961d7795dcb5',
    ),
    ('4084a32b', 11): (
        'c9da8609e68b371e05a36f055e79eb483b8620f7fb27a0e785b6b9dc16e3cf1c',
    ),
    ('37a68013', 14): (
        '4c5d7602e24f12566ba60cc7cb54ab049a2376799398082566abb4d68036de9d',
    ),
    ('37a68013', 15): (
        '4a06b857928954662a68a7b1db1ec30aa022fc700355fd40966b05561b4ad482',
    ),
    ('3163b09b', 8): (
        'fe00dc864465e94c9b5072940dd4898ff2d2718d67da8b47495d9b961aadf016',
    ),
    ('3163b09b', 9): (
        '5def3a4daf92e47b734a6099a13e8d608363c54f078a6caa428d213c6f491699',
    ),
    ('527732c1', 14): (
        'a4565dbe785e3d91d1331ea1b57f8fc1e799c7deb42cf2f88f5789ada9715cb9',
        '25ca31b5f30e777f20be9bd8fcf0c2a169180b375d5c53e90882c41ffe0f23ce',
    ),
    ('1223f2d8', 21): (
        'aec7f693cab0f8717895ca6865bcf6a8bd88dc8e3b29de25ef224d4b722f0702',
    ),
    ('46897530', 24): (
        '917ef5120a9a9013719ff7108013c700ec2b9b28690ef6329c8aa25922799ef3',
    ),
    ('14d08d6a', 9): (
        'c5cb8be0d902308a52ee651ed7ddbc1dc56edc90567da50451432fd9303e5580',
    ),
    ('b23bdd69', 8): (
        'c59fd3d883aee8c7517d399b5307a4902e657a526b53de4dc592dd5c428d72ab',
    ),
    ('6f6147ee', 13): (
        'b6ea554b00b7f91ea2b61a0b4db935ecd5ed7a594fea72483eed860ddb14d287',
    ),
    ('b23bdd69', 17): (
        '31ad277fb1055e05ee9c8198d450942cd9e4f71767ac98d8a50c4d6a440d5c3a',
    ),
    ('4053759f', 7): (
        '1fe07eb8ef49cff45880947ef07975965e5b01e024bc6611d7b94cc0e824e7e2',
    ),
    ('79d6707f', 8): (
        '3c41f97a41d1bf8c2e3bd511c566eee7459610938e16a658868683504b7affd9',
        '056864b048546baeb5c93808f4dc81a3b1d82529f70276fc2404aeebd56131fa',
    ),
    ('79d6707f', 11): (
        '6ce5316f4921c637d5fbc8f6f1a171bb5de92e1bb72d3c445dec636ec6e4a7c0',
    ),
    ('846c0f4b', 8): (
        '9e7d7f15a1fbea933526ce577d9fc16e52ab17cf0610292c7c556af8b39bd08b',
    ),
    ('f5ff409a', 12): (
        '818f34940aec92c3bbdff6263b1879d3e17de539b6c1c26a424620c78c9dfb91',
    ),
    ('42be22c2', 14): (
        '2022de7c7eece0d0e2ac9e4eae81dc833bc17fb14241e7efe7037506226bf9d4',
    ),
    ('2560b912', 14): (
        'b1407eabbf871f7fb0f7485919d2c0a22b32ad14c482ad975d04a161acfd550f',
    ),
    ('1c956502', 27): (
        'b57c0138f4c30af3517d67cdd68c996c5fec83655893bbd8cce3471d07bdf0b4',
        '1a456d546bb80af279aa7434c84802b4f51d063bcbef757ff3af408a5f285259',
    ),
    ('1c956502', 26): (
        '7888a98df1cbc5db59f917d5d455b7bc48bc753b5078ac4fd15790e6d072d6cd',
        'c3ff8cc7af6765134c89709c801c9e4eceb00703947c50aaa3d2e1f677cfe363',
    ),
    ('7608f9d4', 14): (
        'f3be7bcce3f60f58b9b3474c61bb02e1a63ca83fcf86071fca0a06e9b3059c51',
    ),
    ('4b125ec9', 6): (
        '929c37845d314afbd7be19d6a95abde6c1127b14a309f893d144d3eac9777c3c',
    ),
    ('64b1bea3', 8): (
        'ca05dd2824c7dccd2c4e60776d3948f726fd6fdafd09017a9270c07036938294',
    ),
    ('8aec1925', 11): (
        'a1a31067674af1352eac122104c95e5491f2bed3d010fe1f1898d97e935578b4',
    ),
    ('ad360cd7', 9): (
        '6d4b12dd27c858bea89bfd14659b512a16329b50afb6e9a45f540cc3a43fe1bf',
    ),
    ('25091cd0', 9): (
        '0f500779ba9c2fbdf34c64c09b7379cc3950a60ca475da5527350743b54ddcbb',
    ),
    ('c7ad43af', 12): (
        '8ab3bcad8790e716085981f94393b75eed6e4aada3e2102cdb114acc662878a0',
    ),
    ('748f4375', 10): (
        'a854eb6b2b6276501e818b31ef65c5b274d46301716d0cc2d6ae0b336bfecdff',
    ),
    ('21508eb1', 10): (
        '534eb8794c5755b5121536cc90dee469595a064476970e13e3c291cf953f46b6',
    ),
    ('5364f2f2', 16): (
        'e22999b44b9ac4fda7f5db5406217d3b54a420e13d11980351cd85bd17133a21',
    ),
    ('683a850d', 6): (
        '31d1b3d540ecf85228db7797efbe7d198ec5406abd3f6e64f27f684e9a312d29',
    ),
    ('6f6147ee', 14): (
        '8af812cbe25df48d3e1a5296afbb21b475c0ea7c806e219653d8a295bed6587b',
        '8d7a5ffa6ae76bbc3c42b74684bcd5ac2452f4c889cac4dde9a1cb4b0008df29',
        '474cfc4ef798c2fd1cd8df24e5648b805e28200c35d566fc84d1776f86e902d0',
    ),
    ('6f6147ee', 15): (
        '0fa0304453df5ddc04fc268c70f934654cc859e4a83193af1e9ffe2462ca39e6',
    ),
    ('6f6147ee', 12): (
        '08418233e8909d969d15ee6615b4436edddfee0ad6dc9b3e7842bf2c9964337c',
    ),
    ('6f6147ee', 9): (
        '9102171ac3a489230491c24b58e585e86867e103bc950c17a13eb3f3de8bb34c',
    ),
}
_LENGTHS = {}
for prefix, size in _RESERVED:
    _LENGTHS.setdefault(prefix, set()).add(size)


_TOKEN = re.compile(rb"\b[a-z0-9_]{3}\b")


@lru_cache(maxsize=1)
def _nonmatching_windows(prefixes):
    # A change to the prefix index invalidates negative results.
    return set()


def reserved_in_batch(parts):
    """Screen multiple byte strings, preserving token boundaries and short final windows."""
    parts = tuple(parts)
    ends = tuple(accumulate(map(len, parts)))
    return reserved_identifier(b"\n".join(parts), _ends=tuple(n + i for i, n in enumerate(ends)))


def reserved_identifier(data: bytes, *, _ends=()) -> bool:
    data = data.lower()
    for token in _TOKEN.findall(data):
        if sha256(token).hexdigest() in _RESERVED_TOKENS:
            return True
    misses = _nonmatching_windows(frozenset(_LENGTHS))
    # A one-byte stride includes every overlapping window. Sort as integers
    # but recover all four original bytes (including trailing zeros) for hashing.
    block = 1 << 20
    for start in range(0, len(data) - 3, block):
        count = min(block, len(data) - 3 - start)
        windows = np.ndarray((count,), np.uint32, buffer=data, offset=start, strides=(1,))
        fragments = np.unique(windows).view("V4").tolist()
        if len(misses) > 524288:
            misses.clear()
        for fragment in fragments:
            if fragment in misses:
                continue
            prefix = sha256(fragment).hexdigest()[:8]
            sizes = _LENGTHS.get(prefix)
            if sizes is None:
                misses.add(fragment)
                continue
            # A matching prefix can have multiple lengths and occurrences.
            i = data.find(fragment, start, start + block + 3)
            while i >= 0:
                end = _ends[bisect_left(_ends, i)] if _ends else len(data)
                for size in sizes:
                    if sha256(data[i:min(i + size, end)]).hexdigest() in _RESERVED[prefix, size]:
                        return True
                i = data.find(fragment, i + 1, start + block + 3)
    return False
