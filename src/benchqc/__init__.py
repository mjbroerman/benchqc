"""BenchQC: Quality checking for benchmarks."""

from benchqc.qc import qc_check, qc_judge

__all__ = ["qc_judge", "qc_check"]


def main() -> None:
    """Entry point."""
    print("BenchQC - Quality Checking for Benchmarks")
    print()
    print("Usage:")
    print(
        "  inspect eval benchqc/qc_judge -T base_task=bbh -T subset_name=causal_judgement"
    )
    print("  inspect eval benchqc/qc_check -T base_task=gsm8k -T limit=10")
