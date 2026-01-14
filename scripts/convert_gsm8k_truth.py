"""Convert GSM8K Platinum CSV ground truth to JSON format.

This script converts the gsm8k_comparison.csv file from the GSM8K Platinum
benchmark into a standardized JSON format with stable IDs matching the
inspect_evals GSM8K implementation.

Usage:
    python scripts/convert_gsm8k_truth.py
"""

import csv
import json
from pathlib import Path

from inspect_evals.utils import create_stable_id


def status_to_validity_label(status: str) -> int:
    """Map GSM8K platinum status to validity score.

    Args:
        status: One of consensus/verified/not_in_cleaned_set/revised

    Returns:
        Validity label: 0=valid, 1=unclear, 2=invalid

    Raises:
        ValueError: If status is not recognized
    """
    mapping = {
        "consensus": 0,
        "verified": 0,
        "not_in_cleaned_set": 2,
        "revised": 1,
    }

    if status not in mapping:
        msg = f"Unknown status: {status}"
        raise ValueError(msg)

    return mapping[status]


def convert_csv_to_json(
    csv_path: str | Path,
    output_path: str | Path,
    benchmark_name: str = "gsm8k",
) -> None:
    """Convert CSV ground truth to JSON with ID generation.

    Args:
        csv_path: Path to input CSV file
        output_path: Path to output JSON file
        benchmark_name: Benchmark name for ID prefix
    """
    csv_path = Path(csv_path)
    output_path = Path(output_path)

    samples = []
    skipped = 0

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            status = row["status"]

            # Skip rows with empty/None status
            if not status or not status.strip():
                skipped += 1
                continue

            question = row["question"]

            # Generate stable ID using same pattern as inspect_evals
            sample_id = create_stable_id(question, prefix=benchmark_name)

            samples.append(
                {
                    "id": sample_id,
                    "validity_label": status_to_validity_label(status),
                    "reason": None,
                    "original_status": status,
                    "metadata": {
                        "question_preview": question[:80] + "..."
                        if len(question) > 80
                        else question
                    },
                }
            )

    # Create output structure
    output = {
        "format_version": "1.0",
        "benchmark": benchmark_name,
        "source": "gsm8k_platinum",
        "samples": samples,
    }

    # Write JSON with formatting
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Converted {len(samples)} samples to {output_path}")
    if skipped > 0:
        print(f"Skipped {skipped} rows with empty status")


def main() -> None:
    """Run conversion with default paths."""
    repo_root = Path(__file__).parent.parent
    csv_path = repo_root / "data/truth/gsm8k_platinum/gsm8k_comparison.csv"
    output_path = repo_root / "data/truth/gsm8k_platinum/gsm8k_ground_truth.json"

    convert_csv_to_json(csv_path, output_path)


if __name__ == "__main__":
    main()
