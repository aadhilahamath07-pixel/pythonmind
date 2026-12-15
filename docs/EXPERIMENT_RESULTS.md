# PythonMind experiment results

> **Data provenance:** This report consolidates the Config C, D and E metrics recorded in the project's earlier experiment notes. The checkpoint files exist in the repository, but their binary payloads were not decoded during this update. These values are therefore documented as previously recorded results, not newly re-measured values.

## Aggregate comparison

| Experiment | Snapshot | Train loss | Train accuracy | Validation loss | Validation accuracy |
|---|---:|---:|---:|---:|---:|
| Config C | Best recorded validation snapshot | — | 57.78% | 3.1613 | 38.364% |
| Config D | Epoch 10 | — | — | 3.4572 | 34.36% |
| Config E | Best validation checkpoint, epoch 9 | 2.1746 | 49.90% | 3.4405 | 34.55% |
| Config E | Final state, epoch 300 | 0.1514 | 95.28% | 6.1798 | 36.18% |

Config D training accuracy and training loss are intentionally omitted because the recorded summary did not include them.

## Key findings

- Config C has the strongest recorded validation snapshot among these three experiments.
- Config E is a clear overfitting demonstration: training loss fell from 2.1746 at the best-validation checkpoint to 0.1514 by epoch 300, while validation loss increased from 3.4405 to 6.1798.
- Config E's training accuracy reached 95.28%, but validation accuracy was only 36.18%. This gap reinforces that fitting the training examples did not translate into reliable generalization.
- Config D's epoch-10 validation metrics are useful as a checkpoint snapshot, but insufficient for a full comparison of learning dynamics.

## Important metric distinction

Validation token accuracy measures next-token prediction on the validation sequences. It is not syntax success, execution success, or functional correctness for generated programs. Use the fixed benchmark described in [Evaluation Benchmark v1](EVALUATION_BENCHMARK_V1.md) for generation quality.

## Limitations

- These are aggregate snapshots, not complete per-epoch logs.
- Do not draw or infer a continuous training-loss curve from these points.
- The CSV is a compact transcription of the available recorded metrics; blank cells mean unavailable, not zero.
- For reproducible future experiments, the training scripts should persist every epoch's metrics to CSV.

## Files

- [Aggregate metrics CSV](../reports/experiment-summary.csv)
- [Experiment dashboard](visuals/experiment-dashboard.svg)
- [Config E overfitting analysis](visuals/overfitting-analysis.svg)
