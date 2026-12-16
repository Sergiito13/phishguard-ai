"""Command-line entry point for the collector."""

import argparse

from . import __version__


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # argparse normally echoes unexpected arguments, which may contain URLs.
        super().error("invalid arguments (see --help)")


def main() -> int:
    parser = _Parser(
        prog="legitimate-url-collector",
        description="Offline foundation for previously authorized URL inventories.",
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.parse_args()
    parser.print_help()
    return 0
