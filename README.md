# BenchQC - Automated Benchmark Validation

> Work in progress — MARS 4.0 Fellowship Project

A tool that automatically checks benchmarks for runtime validity (eg format correctness and bias absence) and construct validity (eg ambiguity and incoherence).

**Authors**: 
Eitan Sprejer (<eitansprejer@gmail.com>), 
Matthew Broerman (<matt.broerman@gmail.com>)

## Problem

Manually checking benchmarks for validity and reliability is time-consuming and error-prone. Existing approaches either focus on one method, require humans review, or assume knowledge of the answer label and it's correctness.

## Approach

1. Simple model-assisted item checks
2. Simple feature extraction for modeling
3. LLM-judge-assisted instance scoring
4. Optional pairwise instance perturbation testing
5. Optional item set statistics
6. Optional modeling with [HiBayES](https://ukgovernmentbeis.github.io/hibayes/)

## Key Contributions

- Improvement over baseline reliabilty checks 
- Bring your own baselines
- Integrated quality checks from multiple sources (BetterBench, [Agentic Benchmark Checklist](https://arxiv.org/abs/2507.02825), [PlantinumBench](https://arxiv.org/abs/2502.03461),  [Fantastic Bugs](https://arxiv.org/abs/2511.16842))
- Aggregated per-item validity prediction

## Status

Work in progress.

## Implementation Notes

### Task Loading

The QC wrappers (`qc_judge`, `qc_check`, `rs_fix`) now support all ~115+ tasks in [inspect_evals](https://github.com/UKGovernmentBEIS/inspect_evals) through dynamic loading. No hardcoded whitelist is maintained - tasks are loaded directly from the `inspect_evals._registry` module.

### Scorer Fixes

The `rs_fix` wrapper uses a temporary hardcoded list of tasks (`["gsm8k", "math", "aime"]`) that benefit from the fixed numeric scorer. This list will be removed once the [upstream inspect_ai fix](https://github.com/UKGovernmentBEIS/inspect_ai/issues) is merged. For other tasks, `rs_fix` acts as a passthrough wrapper.
