"""Tests for ground truth loading and integration."""

import json
from pathlib import Path

import pytest

from benchqc.ground_truth import load_ground_truth


@pytest.fixture
def ground_truth_path():
    """Path to GSM8K platinum ground truth."""
    repo_root = Path(__file__).parent.parent
    return repo_root / "data/truth/gsm8k_platinum/gsm8k_ground_truth.json"


def test_load_ground_truth(ground_truth_path):
    """Test loading ground truth from JSON."""
    gt = load_ground_truth(str(ground_truth_path))

    assert gt.coverage > 0
    assert gt.benchmark == "gsm8k"
    assert gt.source == "gsm8k_platinum"


def test_ground_truth_coverage(ground_truth_path):
    """Test ground truth has expected number of samples."""
    gt = load_ground_truth(str(ground_truth_path))

    # GSM8K platinum has 1319 samples
    assert gt.coverage == 1319


def test_ground_truth_get_existing(ground_truth_path):
    """Test retrieving ground truth by ID for existing sample."""
    gt = load_ground_truth(str(ground_truth_path))

    # Get any sample ID from the ground truth
    with open(ground_truth_path) as f:
        data = json.load(f)
        sample_id = data["samples"][0]["id"]

    sample = gt.get(sample_id)
    assert sample is not None
    assert sample["id"] == sample_id
    assert sample["validity_label"] in [0, 1, 2]
    assert "original_status" in sample


def test_ground_truth_get_missing(ground_truth_path):
    """Test retrieving ground truth for non-existent ID."""
    gt = load_ground_truth(str(ground_truth_path))

    sample = gt.get("nonexistent_id_12345")
    assert sample is None


def test_ground_truth_has_ground_truth(ground_truth_path):
    """Test checking existence of ground truth."""
    gt = load_ground_truth(str(ground_truth_path))

    # Get any sample ID from the ground truth
    with open(ground_truth_path) as f:
        data = json.load(f)
        sample_id = data["samples"][0]["id"]

    assert gt.has_ground_truth(sample_id) is True
    assert gt.has_ground_truth("nonexistent_id_12345") is False


def test_ground_truth_validity_labels(ground_truth_path):
    """Test all labels are valid (0-2)."""
    gt = load_ground_truth(str(ground_truth_path))

    with open(ground_truth_path) as f:
        data = json.load(f)

    for sample_data in data["samples"]:
        sample = gt.get(sample_data["id"])
        assert sample is not None
        assert sample["validity_label"] in [0, 1, 2]


def test_ground_truth_label_distribution(ground_truth_path):
    """Test label distribution matches expected values."""
    with open(ground_truth_path) as f:
        data = json.load(f)

    labels = [s["validity_label"] for s in data["samples"]]

    # Expected distribution from GSM8K platinum
    assert labels.count(0) == 1199  # valid
    assert labels.count(1) == 10  # unclear
    assert labels.count(2) == 110  # invalid


def test_load_ground_truth_invalid_version(tmp_path):
    """Test loading ground truth with invalid version."""
    invalid_json = tmp_path / "invalid.json"
    invalid_json.write_text(
        json.dumps({"format_version": "2.0", "benchmark": "test", "samples": []})
    )

    with pytest.raises(ValueError, match="Unsupported format version"):
        load_ground_truth(str(invalid_json))


def test_load_ground_truth_missing_fields(tmp_path):
    """Test loading ground truth with missing required fields."""
    # Missing benchmark
    invalid_json = tmp_path / "invalid.json"
    invalid_json.write_text(json.dumps({"format_version": "1.0", "samples": []}))

    with pytest.raises(ValueError, match="Missing required field: benchmark"):
        load_ground_truth(str(invalid_json))

    # Missing samples
    invalid_json.write_text(json.dumps({"format_version": "1.0", "benchmark": "test"}))

    with pytest.raises(ValueError, match="Missing required field: samples"):
        load_ground_truth(str(invalid_json))


def test_load_ground_truth_file_not_found():
    """Test loading non-existent file."""
    with pytest.raises(FileNotFoundError):
        load_ground_truth("nonexistent_file.json")
