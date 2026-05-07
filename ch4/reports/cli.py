from __future__ import annotations

import argparse
import json
from pathlib import Path

from ch4.reports.training_report import generate_training_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate static training reports for a Chapter 4 run directory")
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    written = generate_training_report(args.run_dir)
    print(json.dumps({"written": {name: str(path) for name, path in written.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
