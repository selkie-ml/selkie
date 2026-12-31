"""Shared, pre-JAX path checks for the staging shell and certification CLI."""
import os
from pathlib import Path
import shlex

RAM = Path("/dev/shm")


def ram_path(value, name):
    path = Path(value)
    resolved = path.resolve()
    if not path.is_absolute() or ".." in path.parts or not resolved.is_relative_to(RAM):
        raise ValueError(f"{name} must be under /dev/shm")
    existing = resolved
    while not existing.exists():
        existing = existing.parent
    if existing.stat().st_dev != RAM.stat().st_dev:
        raise ValueError(f"{name} leaves the /dev/shm filesystem")
    return resolved


def check_xla_flags():
    flags = shlex.split(os.environ.get("XLA_FLAGS", ""))
    # XLA also accepts a file of flags. Its contents would bypass this check.
    if flags and not flags[0].startswith("--"):
        raise ValueError("XLA_FLAGS must be explicit options")
    for i, token in enumerate(flags):
        key, sep, value = token.partition("=")
        if key != "--xla_dump_to" and not key.startswith("--xla_dump_hlo_"):
            continue
        if not sep and i+1 < len(flags) and not flags[i+1].startswith("--"):
            value = flags[i+1]
        if key == "--xla_dump_to" or value.lower() not in ("", "true", "false", "0", "1"):
            ram_path(value, "XLA_FLAGS " + key)


if __name__ == "__main__":
    check_xla_flags()
