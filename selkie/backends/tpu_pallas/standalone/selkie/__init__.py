"""Entry package for the TPU certification RAM archive only.

The normal top-level API initializes unrelated device catalogs on import.
Load the shared declarations directly from the unmodified Python sources
and initialize only the TPU registry. No import hooks or generated files.
"""
import ast
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import MappingProxyType


_root = Path(__file__).resolve().parents[4]
# Keep importlib.resources and relative imports rooted at the real package.
__spec__ = spec_from_file_location(__name__, _root / "__init__.py")
__path__ = __spec__.submodule_search_locations


def _declarations(name, constants, **bindings):
    path = _root / (name + ".py")
    spec = spec_from_file_location(f"{__name__}.{name}", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    namespace = vars(module)
    namespace.update(bindings)
    tree = ast.parse(path.read_bytes(), str(path))
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.Import, ast.ImportFrom)):
            nodes.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if isinstance(target, ast.Name) and target.id in constants:
                nodes.append(node)
    exec(compile(ast.Module(nodes, []), str(path), "exec"), namespace)
    if not constants.issubset(namespace):
        raise ImportError(f"missing required declarations in {name}")
    return module


# The simulator imports these names even for TPU-only workloads.
_empty = MappingProxyType({})
target = _declarations("target", {"Pairs", "NVIDIA_SKU_ALIASES", "TPU_HARDWARE_PROFILES"},
                       HARDWARE_PROFILES=_empty, REFERENCE_TARGET_PROFILES=_empty,
                       SYNTHETIC_M5U_PROFILE=None)
model_sim = _declarations("model_sim", {"TARGET_ALIASES", "SUPPORTED_CODECS", "OP_FAMILIES",
                                        "_ATTENTION", "_FAMILY"},
                          EXTENDED_HARDWARE_PROFILES=target.TPU_HARDWARE_PROFILES)
