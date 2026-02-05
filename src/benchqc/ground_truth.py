"""Ground truth data structures and loading for benchmark quality assessment."""

import json
from pathlib import Path
from typing import Any, TypedDict


class GroundTruthSample(TypedDict):
    """Ground truth for a single sample."""

    id: str
    validity_label: int
    reason: str | None
    original_status: str
    metadata: dict[str, Any]


class GroundTruth:
    """Container for ground truth data with O(1) ID lookup."""

    def __init__(self, data: dict[str, Any]) -> None:
        """Index samples by ID.

        Args:
            data: Parsed ground truth JSON data
        """
        self._format_version = data["format_version"]
        self._benchmark = data["benchmark"]
        self._source = data.get("source", "")
        self._samples: dict[str, GroundTruthSample] = {
            sample["id"]: sample for sample in data["samples"]
        }

    def get(self, sample_id: str) -> GroundTruthSample | None:
        """Get ground truth for sample by ID.

        Args:
            sample_id: Sample identifier

        Returns:
            Ground truth sample if found, None otherwise
        """
        return self._samples.get(sample_id)

    def has_ground_truth(self, sample_id: str) -> bool:
        """Check if ground truth exists for sample.

        Args:
            sample_id: Sample identifier

        Returns:
            True if ground truth exists, False otherwise
        """
        return sample_id in self._samples

    @property
    def coverage(self) -> int:
        """Number of samples with ground truth."""
        return len(self._samples)

    @property
    def benchmark(self) -> str:
        """Benchmark name."""
        return self._benchmark

    @property
    def source(self) -> str:
        """Ground truth source."""
        return self._source


def load_ground_truth(path: str) -> GroundTruth:
    """Load and validate ground truth JSON.

    Args:
        path: Path to ground truth JSON file (absolute or relative to cwd)

    Returns:
        GroundTruth object with indexed data

    Raises:
        FileNotFoundError: If path doesn't exist
        ValueError: If JSON is malformed or incompatible version
    """
    # Convert to absolute path if relative
    abs_path = Path(path)
    if not abs_path.is_absolute():
        abs_path = Path.cwd() / path

    with open(abs_path) as f:
        data = json.load(f)

    # Validate format version
    format_version = data.get("format_version")
    if format_version != "1.0":
        msg = f"Unsupported format version: {format_version}"
        raise ValueError(msg)

    # Validate required fields
    if "benchmark" not in data:
        msg = "Missing required field: benchmark"
        raise ValueError(msg)

    if "samples" not in data:
        msg = "Missing required field: samples"
        raise ValueError(msg)

    return GroundTruth(data)
