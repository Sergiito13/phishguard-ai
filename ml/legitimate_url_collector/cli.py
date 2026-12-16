"""Offline aggregate-only CLI."""
import argparse
import json
import sys

from . import __version__
from .operations import ingest, report
from .persistence import transaction


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        super().error("invalid arguments (see --help)")


def main(argv=None):
    parser = _Parser(prog="legitimate-url-collector", allow_abbrev=False,
                     description="Offline provisional inventory counts. No admission or URL export.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")
    for name, description in (
        ("init", "Initialize an empty private directory"),
        ("import", "Read one explicitly authorized local snapshot"),
        ("report", "Show provisional totals"),
        ("export", "Write aggregate JSON to stdout"),
    ):
        sub = commands.add_parser(name, help=description, allow_abbrev=False)
        sub.add_argument("--store", required=True, help="Absolute private directory outside checkout")
        if name == "import":
            sub.add_argument("--config", required=True, help="Absolute local JSON declaration")
            sub.add_argument("--input", required=True, help="Absolute authorized inventory file")
    try:
        args = parser.parse_args(argv)
        if not args.command:
            parser.print_help()
        elif args.command == "init":
            with transaction(args.store, initialize=True):
                pass
            print("Local store initialized.")
        elif args.command == "export":
            print(json.dumps(report(args.store), sort_keys=True))
        else:
            if args.command == "import":
                result = ingest(args.store, args.config, args.input)
                label = "Imported" if result["new_snapshot"] else "Already imported"
            else:
                result = report(args.store)
                label = f"Snapshots={result['snapshots']}"
            counts = " ".join(f"{k}={v}" for k, v in result["provisional"].items())
            print(f"{label}. Provisional observations only. {counts}")
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Check report before retrying.", file=sys.stderr)
        return 130
    except Exception:
        print("Operation failed. Check local storage, authorization, format and limits.", file=sys.stderr)
        return 1
