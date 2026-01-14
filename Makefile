.PHONY: help check format test hooks install clean

help:
	@echo "Flywheel Development Commands"
	@echo ""
	@echo "  make install    Install dependencies with uv"
	@echo "  make hooks      Install pre-commit hooks"
	@echo "  make check      Run ruff and mypy checks"
	@echo "  make format     Format code with ruff"
	@echo "  make test       Run pytest"
	@echo "  make clean      Remove build artifacts"

install:
	uv sync --all-extras

hooks:
	uv run pre-commit install

check:
	uv run ruff check src tests
	uv run mypy src

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

test:
	uv run pytest

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
