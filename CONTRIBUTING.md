# Contributing to benchqc

Thank you for your interest in contributing to benchqc (benchmark quality check) tool! This guide will help you get started with development.


## Getting Started

### Prerequisites

- Python 3.12+ (we use 3.12)
- [uv](https://github.com/astral-sh/uv) for package management

### Initial Setup

1. Install uv:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone the repository:

   ```bash
   git clone <repository-url>
   cd benchqc
   ```

3. Install dependencies (includes dev tools):

   ```bash
   make install
   ```

   This installs the project with all development dependencies (pytest, mypy, ruff, pre-commit).

4. Install pre-commit hooks:

   ```bash
   make hooks
   ```

5. Verify setup:

   ```bash
   make check && make test
   ```

### Environment Variables

- `ANTHROPIC_API_KEY`: Required for running evaluations with LLM models
- Add environment variables to a `.env` file in the project root (gitignored)

### Using the CLI

All `inspect` commands must be run with `uv run` prefix to use the correct virtual environment:

```bash
uv run inspect view          # View evaluation logs
uv run inspect eval ...      # Run evaluations
```

Do NOT use the system `inspect` command directly, as it may use a different environment.

## Development Workflow

### Before You Code

1. Create a feature branch:

   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Ensure your environment is up to date:

   ```bash
   uv sync
   ```

### While Coding

- **Format and lint code**: `make format` (auto-fixes issues)
- **Run type checking**: `uv run mypy src/benchqc`
- **Run tests**: `make test`
- **Run all checks**: `make check` (linting + type checking)

### Pre-commit Hooks

Pre-commit hooks run automatically on `git commit` and include:

- Ruff linting and formatting
- JSON/YAML validation
- Large file detection
- Debug statement detection
- Markdown linting
- uv.lock consistency check

To run hooks manually on all files:

```bash
pre-commit run --all-files
```

## Code Quality Standards

### Linting with Ruff

We use [Ruff](https://docs.astral.sh/ruff/) for linting and formatting.

**Commands:**

- `make format` - Auto-fix issues and format code
- `uv run ruff check src/` - Check only (no fixes)
- `uv run ruff check --fix src/` - Fix issues without formatting

**Key Rules:**

- Google-style docstrings (enforced for public APIs)
- Import sorting (isort)
- Code simplification (flake8-simplify)
- Bug detection (flake8-bugbear)
- Timezone-aware datetime handling (flake8-datetimez)

**Intentional Ignores:**

- `E501`: Line length (formatter handles this automatically)
- `D100-D107`: Docstrings (we only require them for public APIs, not internal code)
- `B006-B011`: Common Python patterns we explicitly allow

**Per-file Exceptions:**

- `tests/**/*.py`: No docstring or bugbear requirements
- `src/benchqc/__init__.py`: Unused imports allowed (for re-exports)

See [pyproject.toml](pyproject.toml) for complete configuration.

### Type Checking with MyPy

We use strict type checking for production code to catch errors early.

**Commands:**

- `uv run mypy src/benchqc` - Check benchqc code (strict mode)
- `uv run mypy .` - Check entire project

**Strictness Levels:**

- `src/benchqc/*`: **STRICT** mode (all checks enabled)
  - No untyped definitions
  - No unimported `Any` types
  - No untyped decorators
- `tests/*`: **RELAXED** mode (untyped definitions allowed)

**Common Patterns:**

```python
# Good: Explicit type annotations
def process_task(task: Task, config: Config) -> Result:
    ...

# Avoid: Implicit Any (will fail MyPy)
def process_task(task, config):  # ❌ MyPy error in benchqc/*
    ...

# When needed: Type ignore with explanatory comment
result = external_lib.call()  # type: ignore[no-untyped-call]
```

**Troubleshooting:**

- `Cannot find implementation or library stub`: Add the module to `[[tool.mypy.overrides]]` in [pyproject.toml](pyproject.toml)
- `Incompatible type` with inspect_ai: Check if you're using the correct Inspect AI types

See [pyproject.toml](pyproject.toml) lines 98-129 for complete configuration.

### Testing with Pytest

We use pytest with async support and custom markers.

**Commands:**

- `make test` - Run all tests
- `uv run pytest tests/` - Run tests directly
- `uv run pytest tests/test_file.py` - Run specific file
- `uv run pytest tests/test_file.py::test_function` - Run specific test
- `uv run pytest -m "not slow"` - Skip slow tests
- `uv run pytest -m "not model"` - Skip LLM-dependent tests
- `uv run pytest --cov=src/benchqc --cov-report=html` - Run with coverage report

**Test Markers:**

- `@pytest.mark.slow`: Tests that take >1 second (useful to skip during rapid development)
- `@pytest.mark.network`: Tests requiring network access
- `@pytest.mark.model`: Tests requiring LLM API calls (requires API key)

**Async Testing:**

```python
import pytest

@pytest.mark.asyncio
async def test_async_function():
    result = await some_async_function()
    assert result == expected
```

**Testing with Actual Eval Logs:**

When adding new features that affect scoring or evaluation behavior, **always verify with actual eval logs**:

```bash
# 1. Run a small eval with the new feature (qc_judge example)
uv run inspect eval benchqc/qc_judge \
  --model openrouter/anthropic/claude-sonnet-4-5 \
  -T base_task=gsm8k \
  -T ground_truth_path=data/truth/gsm8k_platinum/gsm8k_ground_truth.json \
  --limit 3

# 2. Test response generation with fixed scoring (rs_fix example)
uv run inspect eval benchqc/rs_fix \
  --model openrouter/anthropic/claude-haiku-4-5 \
  -T base_task=gsm8k \
  --limit 3

# 3. View the logs to verify correct behavior
uv run inspect view

# 4. Check the log structure programmatically (verify config/structure):
# Inspect provides a Python API for reading eval logs:
#   - list_eval_logs(dir): List log files in a directory
#   - read_eval_log(file, header_only=True): Read log metadata without samples
#   - Log structure: log.eval.task, log.eval.config.*, log.samples
uv run python -c "from inspect_ai.log import list_eval_logs, read_eval_log; log = read_eval_log(sorted(list_eval_logs('./logs', recursive=False), key=lambda x: x.mtime, reverse=True)[0].name, header_only=True); print(f'Task: {log.eval.task}, Epochs: {log.eval.config.epochs}, Limit: {log.eval.config.limit}')"

# 5. Manual verification in inspect view:
# - Verify target field contains expected values
# - Check score values and metadata
# - Ensure sample metadata is preserved correctly
```

This is critical because unit tests may pass while the actual eval behavior is incorrect. Always test the full pipeline before committing changes that affect qc_judge, qc_check, or rs_fix.

**Available BenchQC Tasks:**

- `benchqc/qc_judge` - LLM-judge validity assessment with optional ground truth labels
- `benchqc/qc_check` - Binary quality checks (e.g., answer_in_question)
- `benchqc/rs_fix` - Response generation with fixed numeric scoring

## Git Workflow

### Branch Naming

Follow these conventions:

- Features: `feature/short-description`
- Bug fixes: `fix/issue-description`
- Documentation: `docs/what-changed`
- Refactoring: `refactor/what-changed`

### Commit Messages

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
type(scope): short description

Longer description if needed to explain the "why" behind changes.

- Bullet points for additional details
- Reference issues: Fixes #123
```

**Types:**

- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `refactor`: Code refactoring without behavior changes
- `test`: Adding or updating tests
- `chore`: Maintenance tasks (deps, tooling, etc.)

### Pull Requests

Before submitting a pull request:

1. **Ensure all checks pass:**

   ```bash
   make check && make test
   ```

2. **Update relevant documentation** if you've:
   - Added new features
   - Changed APIs or interfaces
   - Modified configuration options

3. **Add tests** for new functionality:
   - Unit tests for new functions/classes
   - Integration tests for new workflows
   - Use appropriate test markers

4. **Write a clear PR description:**
   - What problem does this solve?
   - What approach did you take?
   - Any breaking changes or migration notes?
   - Link to relevant issues

5. **Request review** from maintainers


## Code of Conduct

- Be respectful and constructive in all interactions
- Follow the code quality standards outlined in this guide
- Ask questions if something is unclear
- Help others when you can

Thank you for contributing to benchqc!
