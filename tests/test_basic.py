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


@pytest.mark.asyncio
async def test_async_placeholder():
    """Placeholder async test."""
    assert True
