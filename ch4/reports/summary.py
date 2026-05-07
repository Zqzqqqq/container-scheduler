from __future__ import annotations

import csv
import json
from pathlib import Path


def write_summary_files(summary: list[dict[str, object]], output_dir: Path, *, formats: tuple[str, ...]) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    if "json" in formats:
        json_path = output_dir / "chapter4_summary.json"
        json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        written["json"] = json_path
    if "csv" in formats:
        csv_path = output_dir / "chapter4_summary.csv"
        fieldnames = list(summary[0].keys()) if summary else []
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if fieldnames:
                writer.writeheader()
                writer.writerows(summary)
        written["csv"] = csv_path
    return written
