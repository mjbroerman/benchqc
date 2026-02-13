# BenchQC - Automated Benchmark Validation

> Work in progress — MARS 4.0 Fellowship Project

A tool that automatically checks benchmarks for runtime validity (eg format correctness and bias absence) and construct validity (eg ambiguity and incoherence).

**Authors**: 
Eitan Sprejer (<eitansprejer@gmail.com>), 
Matthew Broerman (<matt.broerman@gmail.com>)

## Problem

Manually checking benchmarks for validity and reliability is time-consuming and error-prone. Existing approaches either focus on one method, require human review, or assume knowledge of the answer label and its correctness.

## Approach

1. Simple model-assisted item checks
2. Simple feature extraction for modeling
3. LLM-judge-assisted instance scoring
4. Optional pairwise instance perturbation testing
5. Optional item set statistics
6. Optional modeling with [HiBayES](https://ukgovernmentbeis.github.io/hibayes/)

## Key Contributions

- Improvement over baseline reliability checks
- Bring your own baselines
- Integrated quality checks from multiple sources (BetterBench, [Agentic Benchmark Checklist](https://arxiv.org/abs/2507.02825), [PlatinumBench](https://arxiv.org/abs/2502.03461), [Fantastic Bugs](https://arxiv.org/abs/2511.16842), [Model-written eval judge](https://www.lesswrong.com/posts/yxdHp2cZeQbZGREEN/improving-model-written-evals-for-ai-safety-benchmarking))
- Aggregated per-item validity prediction

## Status

**Implemented:**
- `qc_judge`: LLM-based validity judgment with optional ground truth labels
- `qc_check`: Binary quality checks (e.g., answer_in_question detection)
- `rs_fix`: Response generation with fixed numeric scoring for all evals

## Quick Start

```bash
# Run validity judgment with ground truth labels on GSM8K
uv run inspect eval benchqc/qc_judge \
  --model openrouter/anthropic/claude-sonnet-4-5 \
  -T base_task=gsm8k \
  -T ground_truth_path=data/truth/gsm8k_platinum/gsm8k_ground_truth.json \
  --limit 10

# View results
uv run inspect view
```

## Implementation Notes

### Task Loading

The QC wrappers (`qc_judge`, `qc_check`, `rs_fix`) now support all ~115+ tasks in [inspect_evals](https://github.com/UKGovernmentBEIS/inspect_evals) through dynamic loading. No hardcoded whitelist is maintained - tasks are loaded directly from the `inspect_evals._registry` module.

### Performance Optimizations

**QC wrappers apply intelligent defaults to minimize runtime while preserving quality:**

1. **Epochs Override**: Sets `epochs=1` for all QC tasks, overriding base task defaults (e.g., GPQA's 4, GDM Stealth's 10). QC judgment doesn't benefit from multiple epochs. Users can still override with `--epochs N` if needed.

2. **Few-shot Reduction**: Automatically sets zero-shot for QC tasks when base tasks default to few-shot:
   - For BBH: Sets `prompt_type="zero_shot"` (BBH uses pre-made prompts)
   - For GSM8K, DROP, etc.: Sets `fewshot=0` (standard fewshot parameter)
   - Only applies when base task defaults to few-shot (e.g., GSM8K defaults to 10)
   - Reduces runtime from ~26 minutes to ~15 seconds per sample for BBH

3. **Format-Only Solver Wrapping**: Prevents duplicate model calls when composing solvers. The `format_only()` wrapper intercepts the `generate()` parameter with a no-op function, allowing base solvers to perform formatting/prompt engineering without making model calls. This works with any solver type (multiple_choice, chains, custom solvers).

**Impact**: These optimizations provide 4-10× speedup for common evals (GPQA, CyberSecEval, GDM tasks) while maintaining identical evaluation behavior.

### Scorer Fixes

The `rs_fix` wrapper uses a temporary hardcoded list of tasks (`["gsm8k", "math", "aime"]`) that benefit from the fixed numeric scorer. This list will be removed once the [upstream inspect_ai fix](https://github.com/UKGovernmentBEIS/inspect_ai/issues) is merged. For other tasks, `rs_fix` acts as a passthrough wrapper.
