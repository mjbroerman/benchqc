# BenchQC

Quality checking framework for evaluation benchmarks.

## Overview

BenchQC provides general wrappers for any inspect_evals task:

- **qc_judge**: Scores samples 0-2 for validity issues (ambiguity, incoherence)
- **qc_check**: Binary checks (e.g., answer leakage detection)

## Usage

### Judge QC

Wrap any eval with validity judgment:

```bash
inspect eval benchqc/qc_judge \
  --model anthropic/claude-sonnet-4-5-20250929 \
  -T base_task=bbh \
  -T subset_name=causal_judgement \
  -T limit=10
```

All base task options are supported via `**task_kwargs`.

### Check QC

Run binary checks:

```bash
inspect eval benchqc/qc_check \
  --model anthropic/claude-sonnet-4-5-20250929 \
  -T base_task=gsm8k \
  -T check_name=answer_in_question \
  -T limit=10
```

### Programmatic Usage

```python
from inspect_ai import eval
from benchqc import qc_judge

result = eval(
    qc_judge(base_task="bbh", subset_name="causal_judgement", limit=10),
    model="anthropic/claude-sonnet-4-5-20250929"
)
```

## Available Checks

- **answer_in_question**: Detects if answer is leaked in question text

(More checks planned)

## Supported Evals

Currently supported base tasks:

- `bbh` - Big-Bench Hard
- `gsm8k` - Grade School Math 8K

To add support for more evals, update `get_task()` in [utils.py](utils.py).
