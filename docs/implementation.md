# BenchQC Implementation Summary

## Architecture Overview

BenchQC provides general QC wrappers for any inspect_evals task. Both `qc_judge` and `qc_check` follow the same architecture pattern:

```
Base Task → Transform Dataset → Custom Solver → Custom Scorer → QC Results
```

### Key Design Principles

1. **Unified Pattern**: Both `qc_judge` and `qc_check` use the same data flow
2. **Zero-Shot Default**: Override few-shot defaults for efficiency (26 min → 15 sec)
3. **Metadata Storage**: Templates stored in metadata, not in target field
4. **Model Generation**: Both wrappers call the model to generate judgments

## Components

### 1. Task Wrappers (`src/benchqc/qc.py`)

**`qc_judge(base_task, rubric_criteria, **task_kwargs)`**
- Wraps any eval with ambiguity/incoherence judgment
- Scores 0-2 (0=no issues, 1=likely issues, 2=clear issues)
- Automatically overrides few-shot to zero-shot for BBH
- Example: `qc_judge(base_task="bbh", subset_name="causal_judgement")`

**`qc_check(base_task, check_name, **task_kwargs)`**
- Wraps any eval with binary checks
- Scores 0.0/1.0 (pass/fail)
- Currently supports: `answer_in_question` check
- Example: `qc_check(base_task="gsm8k", check_name="answer_in_question")`

### 2. Solvers

**`validity_judge_solver(rubric_criteria)` (`src/benchqc/judge.py`)**
- Reads rubric from `state.metadata["rubric_criteria"]`
- Formats prompt: "Using this rubric, evaluate this task..."
- Calls `generate()` to get model judgment
- Used by: `qc_judge`

**`check_solver(check_template)` (`src/benchqc/check.py`)**
- Reads template from `state.metadata["rubric_criteria"]`
- Formats template with `{input}` and `{original_target}`
- Calls `generate()` to get model check result
- Used by: `qc_check`

### 3. Scorers

**`validity_scorer()` (`src/benchqc/judge.py`)**
- Extracts 0/1/2 from model output using regex
- Stores rubric and original_target in score metadata
- Returns Score(value, explanation, metadata)

**`check_scorer(check_name)` (`src/benchqc/check.py`)**
- Parses PASS/FAIL from model output
- Returns Score(1.0=pass, 0.0=fail)
- Stores check_name and passed boolean in metadata

### 4. Utilities (`src/benchqc/utils.py`)

**`transform_dataset_for_judge(dataset, rubric_criteria)`**
- Preserves original target (e.g., "Yes", "42")
- Stores template in `metadata["rubric_criteria"]`
- Stores original target in `metadata["original_target"]`
- Used by: Both `qc_judge` and `qc_check`

**`get_task(task_name)`**
- Dynamically imports task from inspect_evals
- Supports: "bbh", "gsm8k"
- Returns task function that accepts options

## Data Flow Example

### Input (Original BBH Sample)
```python
Sample(
    input="Q: Did Frank intentionally shoot his neighbor?",
    target="No",
    choices=["Yes", "No"],
    metadata={"dataset_name": "causal_judgement"}
)
```

### After Transform
```python
Sample(
    input="Q: Did Frank intentionally shoot his neighbor?",  # Unchanged
    target="No",  # PRESERVED (not replaced with rubric)
    metadata={
        "dataset_name": "causal_judgement",  # Preserved
        "original_target": "No",  # Added
        "rubric_criteria": "Does the setup have ambiguity..."  # Added
    }
)
```

### Solver Processing
```python
# Solver reads from metadata
rubric = state.metadata["rubric_criteria"]
prompt = f"Evaluate this task: {state.input_text}\nRubric: {rubric}"
# Calls generate() -> model response
```

### Scorer Output
```python
Score(
    value=0,  # or 1, 2
    explanation="Analysis: No ambiguity detected...",
    metadata={
        "rubric_criteria": "Does the setup have ambiguity...",
        "original_target": "No"
    }
)
```

## Performance Optimizations

### Zero-Shot Override for BBH

**Problem**: BBH defaults to `prompt_type="answer_only"` (3-shot), concatenating 3 examples:
- Single sample runtime: 26 minutes
- Input length: ~3000 chars with 4 questions

**Solution**: Override to `prompt_type="zero_shot"`:
- Single sample runtime: 15 seconds
- Input length: ~700 chars with 1 question

**Implementation**: Automatic override in `qc_judge()` (lines 47-48)

**Test Coverage**: `tests/test_prompt_length.py` verifies zero-shot is used

### Future Tasks

When adding support for new tasks, check if they default to few-shot:
```python
# In qc_judge(), add similar override:
if base_task == "mmlu" and "prompt_type" not in task_kwargs:
    task_kwargs["prompt_type"] = "zero_shot"
```

## Testing Strategy

### Unit Tests
- `test_judge.py` - Judge scorer regex patterns
- `test_check.py` - Check scorer PASS/FAIL parsing
- `test_utils.py` - Dataset transformation

### Integration Tests
- `test_qc_integration.py` - Task creation without model calls
- `test_prompt_length.py` - Verify zero-shot/single-shot usage

### Eval Tests (Slow, requires model)
- `test_eval_logs.py` - Full end-to-end with model calls
  - `test_qc_judge_creates_log` - BBH judge
  - `test_qc_judge_gsm8k_creates_log` - GSM8K judge
  - `test_qc_check_creates_log` - GSM8K check

Run tests:
```bash
# Fast tests (no model)
make test

# With model tests (slow)
uv run pytest -m model

# Specific test
uv run pytest tests/test_prompt_length.py -v
```

## Usage Examples

### Command Line (via inspect)

```bash
# Judge BBH for ambiguity
inspect eval benchqc/qc_judge \
  --model anthropic/claude-sonnet-4-5-20250929 \
  -T base_task=bbh \
  -T subset_name=causal_judgement \
  -T limit=10

# Check GSM8K for answer leakage
inspect eval benchqc/qc_check \
  --model anthropic/claude-sonnet-4-5-20250929 \
  -T base_task=gsm8k \
  -T check_name=answer_in_question \
  -T limit=10

# View results
uv run inspect view
```

### Programmatic

```python
from inspect_ai import eval_async
from benchqc import qc_judge, qc_check

# Judge validity
task = qc_judge(
    base_task="bbh",
    subset_name="causal_judgement",
)
results = await eval_async(
    task,
    model="anthropic/claude-sonnet-4-5-20250929",
    limit=10
)

# Run check
task = qc_check(
    base_task="gsm8k",
    check_name="answer_in_question",
)
results = await eval_async(task, model="...", limit=10)
```

## Log Structure

Logs are created in `./logs/` with structure:

```
log.eval.task = "benchqc/qc_judge"
log.eval.model = "anthropic/claude-sonnet-4-5-20250929"
log.samples[0]:
  .input = "Original task question"
  .target = "Original answer (e.g., 'No', '42')"
  .output.completion = "Model's judgment/check response"
  .score.value = 0-2 (judge) or 0.0/1.0 (check)
  .score.metadata:
    - rubric_criteria: Full rubric/check template
    - original_target: Original answer
  .metadata:
    - rubric_criteria: Same as score.metadata
    - original_target: Same as score.metadata
    - dataset_name: e.g., "causal_judgement"
```

## Future Enhancements

### Short Term
1. Add support for more inspect_evals tasks (MMLU, ARC, etc.)
2. Implement additional binary checks (bias, format coherence, etc.)
3. Multi-model support (use `grader_model` parameter)

### Long Term
1. Aggregate QC metrics across entire benchmarks
2. Feature extraction (token counts, complexity via hibayes)
3. Custom CLI: `benchqc judge <eval>` wrapper
4. Quality prediction models based on check results

## Notes

- **`grader_model` parameter**: Reserved for future use, maps to `--model` flag
- **Target field**: Currently contains original answer, never the rubric/template. Future work will move original answer to metadata, and target with be validity ground truth.
- **Metadata storage**: Templates stored in `metadata["rubric_criteria"]` for both judge and check
- **Solver pattern**: Both solvers read from metadata and call `generate()`
