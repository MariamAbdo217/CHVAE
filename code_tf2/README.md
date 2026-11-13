# Synthetic credit dataset (known dependency graph)

10 features mimicking the real credit data, plus a `default` label (1 = default / reject, 15% of rows).
20,000 rows, seed 0. Regenerate or change size with `generate(n, seed, realistic)` in `synthetic_credit.py`.

## Files
| File | What it is |
|---|---|
| `synthetic_credit_clean.csv` | All variables continuous, additive noise. Use for graph-learning tests (DirectLiNGAM vs DAG-GNN). |
| `synthetic_credit_realistic.csv` | Counts rounded and clipped at 0, like the real data. Use for the full counterfactual pipeline. |
| `true_adjacency.csv` | Ground-truth graph. Row = parent, column = child (`A[i,j]=1` means i → j). |
| `true_edges.csv` | Edge list with type (linear / nonlinear) and description. |
| `synthetic_credit.py` | Generator, plus `true_expected(df)` and `dependency_violation(df)` to score any row (e.g. a counterfactual) against the TRUE rules. |

## The graph (13 edges: 7 linear, 6 nonlinear)

```
age ──► monthly_income ──► debt_ratio ──► revolving_utilization ──► times_late_30_59 ──► times_late_60_89 ──► times_late_90
 │            │    │            ▲                  ▲        │                                                    ▲
 │            │    └► real_estate_loans            │        └────────────────────────────────────────────────────┘
 │            ▼                 │                  │
 ├──────► open_credit_lines ────┼──────────────────┘
 └──────► num_dependents ───────┘
```

Root: `age` ~ Uniform(21, 80).

| Child | = expected value from parents | + noise std |
|---|---|---|
| monthly_income | 2000 + 6000·exp(−((age−48)/15)²) | 500 |
| num_dependents | 0.3 + 2.2·exp(−((age−40)/10)²) | 0.5 |
| open_credit_lines | 2 + 0.08·age + 0.0008·income | 1.5 |
| debt_ratio | 1200 / income + 0.05·dependents | 0.05 |
| revolving_utilization | 0.25 + 0.9·sigmoid(6·(debt_ratio − 0.4)) − 0.025·open_lines | 0.08 |
| times_late_30_59 | 0.2 + 3·utilization³ | 0.4 |
| times_late_60_89 | 0.5·late_30_59 | 0.3 |
| times_late_90 | 0.6·late_60_89 + 4·max(0, utilization − 0.7) | 0.3 |
| real_estate_loans | 0.3 + 0.00025·income | 0.4 |

Noise is uniform (non-Gaussian), so DirectLiNGAM's assumptions hold on the linear edges: a fair comparison.

Label: P(default) = sigmoid(b + 0.8·late_90 + 0.5·late_60_89 + 0.3·late_30_59 + 2.5·utilization + 1.5·debt_ratio − 0.02·(age − 45)), with b chosen for a 15% default rate. The label is not part of the feature graph.

## What to expect
How much of each child's variance its parents explain (R², clean data):

| Child | Linear fit | True equation |
|---|---|---|
| monthly_income | 0.03 | 0.95 |
| num_dependents | 0.19 | 0.70 |
| debt_ratio | 0.70 | 0.90 |
| times_late_30_59 | 0.55 | 0.69 |
| times_late_90 | 0.59 | 0.67 |
| linear edges (open lines, late_60_89, real estate) | same as true | |

The inverted-U edges (age → income, age → dependents) are almost invisible to a linear method, so DirectLiNGAM should struggle there and DAG-GNN / the GAT should do better.

## True dependency score
`dependency_violation(df)` returns |actual − expected| / noise_std per feature and the max.
- Clean data: real rows never exceed 1.73 (the bound of uniform noise). Above ~3 is a clear violation.
- Realistic data: rounding adds error, so real rows reach ~3.3. Calibrate the pass line on real rows (e.g. 99th percentile) instead of using a fixed value.
