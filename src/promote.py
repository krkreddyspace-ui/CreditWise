"""CLI tool to promote a registered model version to champion (`python -m src.promote --version X`)."""

from __future__ import annotations

import argparse

from src.registry import promote_version


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote a CreditWise model version to champion.")
    parser.add_argument("--version", required=True, help="Registered version tag under models/registry/")
    args = parser.parse_args()
    pointer = promote_version(args.version)
    print(f"Promoted champion -> {pointer['champion_version']} ({pointer['model_name']})")


if __name__ == "__main__":
    main()
