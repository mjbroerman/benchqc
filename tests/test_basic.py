"""Basic tests to verify setup."""

import pytest


def test_import():
    """Test that benchqc package can be imported."""
    import benchqc

    assert benchqc is not None


def test_main():
    """Test that main function exists."""
    from benchqc import main

    assert callable(main)


def test_qc_judge_import():
    """Test that qc_judge can be imported."""
    from benchqc import qc_judge

    assert callable(qc_judge)


def test_qc_check_import():
    """Test that qc_check can be imported."""
    from benchqc import qc_check

    assert callable(qc_check)


@pytest.mark.asyncio
async def test_async_placeholder():
    """Placeholder async test."""
    assert True
