"""Command-line entry point for the numerical checker."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Callable

from .._platform import configure_utf8_stdio
from .types import ExitCode, Tier


class _JsonDestination(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            namespace.duplicate_json_destination = True
        setattr(namespace, self.dest, values)


@dataclass
class _JsonOutput:
    """A backend may pin a file before running and supply its own publisher."""
    stack: ExitStack
    path: str | None
    publish: Callable | None = None


def register_subparser(commands, *, json_errors=False):
    options = {"json_errors": True} if json_errors else {}
    parser = commands.add_parser("numcheck", help="Run numerical checks or replay a failure",
                                 **options)
    parser.set_defaults(run=run_numcheck)
    parser.add_argument("--tier", choices=[t.value for t in Tier], default="quick")
    parser.add_argument("--budget-s", type=float)
    parser.add_argument("--backend")
    parser.add_argument("--arch")
    parser.add_argument("--ops", action="append", help="Case names, repeated or comma-separated")
    parser.add_argument("--checks", action="append", help="Check groups, repeated or comma-separated")
    parser.add_argument("--seed", type=int, default=30017)
    parser.add_argument("--max-new-compiles", type=int)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--repro", metavar="FILE", help="Read a JSON recipe, or - for stdin")
    parser.add_argument("--json", nargs="?", const="-", metavar="FILE", action=_JsonDestination,
                        help="Print strict JSON or write it to FILE")
    parser.add_argument("--json-path", "--out", "--json-out", metavar="FILE", action=_JsonDestination)
    parser.add_argument("--list", action="store_true")
    return parser


def _names(args):
    if args is None:
        return None
    return tuple(dict.fromkeys(name.strip() for group in args for name in group.split(",")))


def run_numcheck(args, *, backend_dispatch=None, registry=None):
    configure_utf8_stdio()

    from .registry import default_registry
    from .report import dumps, format_report
    from .runner import run_suite
    from .shrink import read_recipe

    stack = ExitStack()
    try:
        registry = default_registry(registry)
        if (getattr(args, "duplicate_json_destination", False)
                or args.json_path is not None and args.json not in (None, "-")):
            raise ValueError("specify only one JSON destination")
        path = args.json_path if args.json_path is not None else args.json
        output = _JsonOutput(stack, path if path != "-" else None)
        backend = args.backend if args.backend is not None else "cpu"
        repro_text = None
        external = backend_dispatch is not None and backend != "cpu"
        if args.repro is not None and (not args.list or external):
            if args.ops or args.checks:
                raise ValueError("replay selects its own cases and checks")
            repro_text = sys.stdin.read() if args.repro == "-" else Path(args.repro).read_text()
            try:
                obj = json.loads(repro_text)
            except RecursionError as exc:
                raise ValueError("invalid repro: nested too deeply") from exc
            if isinstance(obj, dict) and "backend" in obj:
                if args.backend is not None and obj["backend"] != args.backend:
                    raise ValueError("replay backend does not match requested backend")
                backend = obj["backend"]

        dispatched = None
        if backend_dispatch is not None and backend != "cpu" and backend not in registry.list_backends():
            dispatched = backend_dispatch(backend, args=args, names=_names, repro_text=repro_text,
                                          output=output)
            if dispatched is None:
                registry.resolve_backend(backend)
        if dispatched is not None:
            result, human, code = dispatched
        elif args.list:
            result = {"backends": registry.list_backends(), "cases": registry.list_cases()}
            human = "\n".join(f"{k}  {', '.join(v)}" for k, v in result.items())
            code = ExitCode.PASS
        else:
            recipe = read_recipe(repro_text, registry) if repro_text is not None else None
            result = run_suite(registry=registry, tier=args.tier, backend=backend,
                               ops=_names(args.ops), checks=_names(args.checks), seed=args.seed,
                               budget_s=args.budget_s, max_new_compiles=args.max_new_compiles,
                               cold=args.cold, arch=args.arch, repro=recipe)
            human, code = format_report(result), result.exit_code
        if path is None:
            print(human)
        else:
            try:
                if args.json == "-" or path == "-":
                    print(dumps(result))
                if output.publish is not None:
                    output.publish(result)
                elif output.path is not None:
                    Path(output.path).write_text(dumps(result) + "\n", encoding="utf-8")
            except (OSError, ValueError) as exc:
                print(f"numcheck failed to write JSON — {exc}", file=sys.stderr)
                return int(code or ExitCode.INFRA_ERROR)
        return int(code)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        code = ExitCode.INFRA_ERROR if isinstance(exc, OSError) else ExitCode.INVALID_CLI
        if args.json or args.json_path:
            print(dumps({"error": str(exc), "exit_code": code}))
        else:
            print(f"numcheck failed — {exc}", file=sys.stderr)
        return int(code)
    finally:
        stack.close()
