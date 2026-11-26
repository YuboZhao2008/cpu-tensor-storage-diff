"""Run a deterministic CPU storage demonstration."""

import argparse
import json

import torch

from .report import StorageReport, compare_storage


def demo() -> StorageReport:
    """Build a small, fixed set of views and copies for comparison."""
    base = torch.arange(12, dtype=torch.float32, device="cpu")
    sliced = base[2:6]
    cloned = sliced.clone()
    return compare_storage(
        {"base": base},
        {
            "reshape view": base.view(3, 4),
            "slice": sliced,
            "empty slice": base[3:3],
            "clone of slice": cloned,
            "view of clone": cloned[1:],
            "float64 copy": sliced.to(torch.float64),
            "independent A": torch.full((4,), 7, dtype=torch.float32, device="cpu"),
            "independent B": torch.full((4,), 7, dtype=torch.float32, device="cpu"),
            "standalone empty": torch.empty(0, dtype=torch.float32, device="cpu"),
        },
    )


def format_report(report: StorageReport) -> str:
    """Render the report without exposing raw storage addresses."""
    lines = [
        f"{'Tensor':<18} {'dtype':<8} {'Logical B':>9} {'Backing B':>9} "
        f"{'ID':<4} {'Relation'}",
        "-" * 70,
    ]
    for row in report["inputs"] + report["outputs"]:
        storage_id = row["storage_id"] or "-"
        lines.append(
            f"{row['name']:<18} {row['dtype']:<8} "
            f"{row['logical_bytes']:>9} {row['storage_bytes']:>9} "
            f"{storage_id:<4} {row['relation']}"
        )
    totals = report["totals"]
    lines.extend(
        [
            "",
            f"Unique input: {totals['input_backing_bytes']} B | "
            f"Unique output: {totals['output_backing_bytes']} B | "
            f"Shared: {totals['shared_backing_bytes']} B",
            f"New relative to inputs: {totals['new_backing_bytes']} B | "
            f"Combined: {totals['combined_backing_bytes']} B",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the same report as JSON")
    args = parser.parse_args()
    report = demo()
    print(json.dumps(report, indent=2) if args.json else format_report(report))


if __name__ == "__main__":
    main()
