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
