| Metric | Baseline (C-CHVAE) | Linear filter (M1) | Linear rank (M1) | GAT filter | GAT rank | GAT filter + actionability | Diverse-3 | GAT filter, stable graphs | GAT rank, stable graphs | GAT filter, 1 DAG-GNN graph | GAT rank, 1 DAG-GNN graph |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Validity | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 56.5% | 53.7% | 100.0% | 100.0% | 100.0% | 100.0% |
| Coverage | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 56.5% | 53.7% | 100.0% | 100.0% | 100.0% | 100.0% |
| Proximity (lower = closer) | 5.77 | 6.54 | 5.62 | 7.24 | 6.37 | 4.90 | 4.39 | 6.65 | 5.98 | 7.11 | 5.88 |
| Sparsity (features changed) | 4.60 | 5.18 | 4.63 | 5.45 | 4.99 | 3.72 | 3.59 | 4.96 | 4.77 | 5.22 | 4.90 |
| Plausibility | 99.3% | 100.0% | 98.6% | 100.0% | 100.0% | 100.0% | 100.0% | 98.0% | 98.6% | 98.6% | 100.0% |
| Violations, TRUE equations | 71.4% | 46.3% | 63.3% | 13.6% | 32.7% | 7.2% | 6.3% | 56.5% | 55.1% | 44.2% | 61.9% |
| Violations, own score | 89.1% | 0.0% | 55.1% | 0.0% | 44.2% | 0.0% | 0.0% | 0.0% | 38.8% | 0.0% | 67.3% |
| Violations, linear judge | 72.1% | - | - | 34.0% | 38.8% | 4.8% | 2.5% | 37.4% | 36.1% | 28.6% | 49.7% |
| Erases past history | 98.6% | 97.3% | 98.0% | 98.6% | 98.6% | 0.0% | 0.0% | 99.3% | 99.3% | 99.3% | 99.3% |
| Effort (weighted distance) | 7.02 | 8.10 | 6.70 | 8.66 | 7.67 | 9.86 | 8.30 | 7.93 | 7.14 | 8.17 | 7.04 |
| Search time (s/person) | 0.060 | 0.062 | 0.074 | 0.162 | 0.160 | 2.227 | 2.314 | 0.160 | 0.140 | 0.157 | 0.148 |
