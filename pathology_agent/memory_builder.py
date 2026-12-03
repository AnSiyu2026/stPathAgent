from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from pathology_agent.experience_memory import load_case_metadata, make_memory_record
from pathology_agent.io_utils import ensure_dir, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a lightweight training-set experience memory from completed agent case outputs."
    )
    parser.add_argument(
        "--input_dir",
        action="append",
        required=True,
        help="Training output directory or cases directory. Can be passed multiple times.",
    )
    parser.add_argument("--output", required=True, help="Output JSONL memory file")
    parser.add_argument("--task_filter", action="append", default=None, help="Keep only matching metadata row Task values")
    parser.add_argument("--source_name", default="", help="Optional source label stored in each memory record")
    parser.add_argument(
        "--include_incomplete",
        action="store_true",
        help="Include cases whose final_result status is not sufficient.",
    )
    parser.add_argument(
        "--summary_json",
        default=None,
        help="Optional path for a small build summary JSON. Defaults to <output>.summary.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = Path(args.output).resolve()
    ensure_dir(output_path.parent)

    task_filter = set(args.task_filter or [])
    records = []
    skipped = Counter()
    for input_value in args.input_dir:
        for case_dir in iter_case_dirs(Path(input_value).resolve()):
            result_path = case_dir / "final" / "final_result.json"
            if not result_path.exists():
                skipped["missing_final_result"] += 1
                continue
            result = load_json(result_path)
            if not isinstance(result, dict):
                skipped["malformed_final_result"] += 1
                continue
            if not args.include_incomplete and result.get("status") != "sufficient":
                skipped["non_sufficient"] += 1
                continue

            metadata = load_case_metadata(case_dir)
            row = metadata.get("row") if isinstance(metadata.get("row"), dict) else {}
            if task_filter and row.get("Task") not in task_filter:
                skipped["task_filtered"] += 1
                continue

            record = make_memory_record(
                case_dir=case_dir,
                result=result,
                metadata=metadata,
                source=args.source_name or Path(input_value).resolve().name,
            )
            if record is None:
                skipped["missing_label_or_features"] += 1
                continue
            records.append(record)

    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")

    summary = {
        "output": str(output_path),
        "records": len(records),
        "skipped": dict(skipped),
        "task_counts": dict(Counter(record.get("task_key", "") for record in records)),
        "label_value_counts": dict(Counter(record.get("label_value", "") for record in records)),
    }
    summary_path = Path(args.summary_json).resolve() if args.summary_json else output_path.with_suffix(output_path.suffix + ".summary.json")
    save_json(summary, summary_path)
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return 0


def iter_case_dirs(input_dir: Path) -> list[Path]:
    root = input_dir / "cases" if (input_dir / "cases").is_dir() else input_dir
    if not root.is_dir():
        return []
    return sorted(path for path in root.iterdir() if path.is_dir())


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
