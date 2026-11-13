# Slide material: C-CHVAE baseline vs. our dependency filter (GMSC)

All numbers come from `code_tf2/results_dependency.txt` and `code_tf2/counterfactuals_*.csv` (one run: 5 epochs, test split 10%, seed 619, logistic-regression classifier).

## 1. Results table: before (baseline) vs. after (our filter)

65 test people were rejected by the classifier; both methods searched for all 65.

| Metric | What it means | Before (baseline) | After (our filter) |
|---|---|---|---|
| Validity | suggestion really gets approved | 100.0% | 100.0% |
| Coverage | people who got a suggestion | 100.0% | 100.0% |
| Proximity | how much must change (standardized L1, lower = better) | 1.9204 | 1.9457 |
| Sparsity | features changed out of 8 (lower = better) | 2.55 | 2.57 |
| Plausibility | all values possible (inside training range) | 90.8% | 89.2% |
| Dependency violations | suggestions that break the learned rules (lower = better) | 13.8% (9 of 65) | 0.0% (0 of 65) |
| Search time | seconds per person | 0.016 | 0.016 |

Graph learning time (once): 2.45 s.

Note: the dependency-violation row is measured with the same learned rules the filter uses, so the filter is expected to win on it.

## 2. Counterfactual examples (real outputs of the baseline)

Risk = probability of "serious late payment" from the classifier (above 50% = rejected). "Person #" = the point column in the counterfactual CSV files. Only features that changed by more than 1% are listed; age and dependents never change.

Chosen to be easy to read: people without the special "98" code and without impossible values.

### Example 1: person #2, age 64, dependents: 0

| Feature | Now | Suggested |
|---|---|---|
| Credit-card use (ratio) | 0.50 | 0.44 |
| Debt ratio | 1.21 | 1.05 |
| Monthly income | 2,877 | 3,205 |
| Times late 90+ days | 10 | 0 |
| Times late 60-89 days | 2 | 0 |
| **Risk** | **60% (rejected)** | **4% (approved)** |

### Example 2: person #6, age 48, dependents: 1

| Feature | Now | Suggested |
|---|---|---|
| Debt ratio | 0.17 | 0.07 |
| Monthly income | 2,700 | 2,538 |
| Times late 90+ days | 7 | 0 |
| **Risk** | **79% (rejected)** | **6% (approved)** |

### Example 3: person #26, age 30, dependents: 1

| Feature | Now | Suggested |
|---|---|---|
| Credit-card use (ratio) | 1.00 | 1.05 |
| Debt ratio | 0.05 | 0.23 |
| Monthly income | 3,000 | 3,452 |
| Times late 90+ days | 7 | 0 |
| **Risk** | **88% (rejected)** | **11% (approved)** |

### Example 4: person #29, age 42, dependents: 0

| Feature | Now | Suggested |
|---|---|---|
| Credit-card use (ratio) | 1.00 | 1.03 |
| Times late 30-59 days | 1 | 0 |
| Debt ratio | 0.23 | 0.25 |
| Monthly income | 5,560 | 4,935 |
| Times late 90+ days | 14 | 0 |
| Times late 60-89 days | 1 | 0 |
| **Risk** | **99% (rejected)** | **7% (approved)** |

### Example 5: person #50, age 34, dependents: 3

| Feature | Now | Suggested |
|---|---|---|
| Debt ratio | 0.02 | 0.14 |
| Monthly income | 2,710 | 3,497 |
| Open credit lines | 0 | 1 |
| Times late 90+ days | 10 | 0 |
| **Risk** | **98% (rejected)** | **10% (approved)** |

## 3. Example where our filter changed the answer (person #13)

Age 39, dependents: 2. In the data this person has the special code 98 in all three "times late" columns.

| Feature | Now | Baseline suggests | Our filter suggests |
|---|---|---|---|
| Credit-card use (ratio) | 1.00 | 0.99 | 0.97 |
| Times late 30-59 days | 98 | 1 | 1 |
| Debt ratio | 0.00 | 0.23 | 0.18 |
| Monthly income | 1,264 | 1,505 | 1,136 |
| Times late 90+ days | 98 | 0 | 1 |
| Times late 60-89 days | 98 | 8 | 1 |
| **Risk** | **82%** | **0%** | **10%** |

The baseline says "be late 60-89 days 8 times, but never 90+ days". This breaks the learned rule "late 60-89 days -> late 90+ days", so our filter rejected it and chose a suggestion with a consistent late-payment pattern (1, 1, 1).

Why the baseline did this: the classifier gives "times late 60-89 days" a negative weight (-1.04), so more of these late payments lowers the risk. The baseline exploits this shortcut.

## 4. Honest example: a suggestion that is not possible (person #3)

| Feature | Now | Suggested |
|---|---|---|
| Debt ratio | 0.30 | -0.02 |
| Monthly income | 3,500 | 3,304 |
| Times late 90+ days | 4 | 0 |
| **Risk** | **58%** | **12%** |

A negative debt ratio cannot exist. Our dependency filter does not catch this, because it checks how features fit together, not whether a single value is possible.

## 5. Learned dependency graph

Picture: `slides/dependency_graph_full.png` (all 34 learned arrows).

Learned causal order: NumberOfDependents -> age -> NumberOfTime60-89DaysPastDueNotWorse -> NumberOfTimes90DaysLate -> NumberOfTime30-59DaysPastDueNotWorse -> NumberOfOpenCreditLinesAndLoans -> RevolvingUtilizationOfUnsecuredLines -> NumberRealEstateLoansOrLines -> DebtRatio -> MonthlyIncome

| Parent | -> | Child | Weight |
|---|---|---|---|
| NumberOfDependents | -> | age | -0.085 |
| age | -> | RevolvingUtilizationOfUnsecuredLines | -0.169 |
| NumberOfDependents | -> | RevolvingUtilizationOfUnsecuredLines | +0.028 |
| NumberOfTime30-59DaysPastDueNotWorse | -> | RevolvingUtilizationOfUnsecuredLines | +0.124 |
| NumberOfOpenCreditLinesAndLoans | -> | RevolvingUtilizationOfUnsecuredLines | -0.074 |
| NumberOfTimes90DaysLate | -> | RevolvingUtilizationOfUnsecuredLines | +0.099 |
| age | -> | NumberOfTime30-59DaysPastDueNotWorse | -0.026 |
| NumberOfDependents | -> | NumberOfTime30-59DaysPastDueNotWorse | +0.027 |
| NumberOfTimes90DaysLate | -> | NumberOfTime30-59DaysPastDueNotWorse | +0.315 |
| NumberOfTime60-89DaysPastDueNotWorse | -> | NumberOfTime30-59DaysPastDueNotWorse | +0.544 |
| age | -> | DebtRatio | -0.146 |
| RevolvingUtilizationOfUnsecuredLines | -> | DebtRatio | +0.049 |
| NumberOfOpenCreditLinesAndLoans | -> | DebtRatio | +0.057 |
| NumberRealEstateLoansOrLines | -> | DebtRatio | +0.210 |
| age | -> | MonthlyIncome | +0.258 |
| NumberOfDependents | -> | MonthlyIncome | +0.233 |
| RevolvingUtilizationOfUnsecuredLines | -> | MonthlyIncome | +0.113 |
| DebtRatio | -> | MonthlyIncome | -1.297 |
| NumberOfOpenCreditLinesAndLoans | -> | MonthlyIncome | +0.329 |
| NumberRealEstateLoansOrLines | -> | MonthlyIncome | +0.674 |
| NumberOfTime60-89DaysPastDueNotWorse | -> | MonthlyIncome | -0.059 |
| age | -> | NumberOfOpenCreditLinesAndLoans | +0.486 |
| NumberOfDependents | -> | NumberOfOpenCreditLinesAndLoans | +0.108 |
| NumberOfTime30-59DaysPastDueNotWorse | -> | NumberOfOpenCreditLinesAndLoans | +0.189 |
| NumberOfTimes90DaysLate | -> | NumberOfOpenCreditLinesAndLoans | -0.452 |
| NumberOfTime60-89DaysPastDueNotWorse | -> | NumberOfOpenCreditLinesAndLoans | -0.073 |
| age | -> | NumberOfTimes90DaysLate | -0.048 |
| NumberOfTime60-89DaysPastDueNotWorse | -> | NumberOfTimes90DaysLate | +0.647 |
| age | -> | NumberRealEstateLoansOrLines | +0.087 |
| NumberOfDependents | -> | NumberRealEstateLoansOrLines | +0.122 |
| RevolvingUtilizationOfUnsecuredLines | -> | NumberRealEstateLoansOrLines | +0.028 |
| NumberOfOpenCreditLinesAndLoans | -> | NumberRealEstateLoansOrLines | +0.393 |
| NumberOfTimes90DaysLate | -> | NumberRealEstateLoansOrLines | -0.020 |
| age | -> | NumberOfTime60-89DaysPastDueNotWorse | -0.067 |

## 6. Overall pattern in all 65 suggestions

- 59 of 65 suggestions lower "times late 90+ days".
- 53 of 65 lower "times late 30-59 days".
- 10 of 65 people have the special code 98 in the data.
- 6 of 65 baseline suggestions contain a negative value (impossible).

## 7. The most realistic examples (our filter's output)

How they were chosen (no hand-picking): of the 65 suggestions, 53 pass all realism checks (every value possible, no "98" code, below the dependency line). These were ranked by fewest features changed (sparsity), then smallest total change (standardized L1). The top 4 are shown. Every feature that moved by more than 1% is listed.

### Realistic example 1: person #6, age 48, dependents: 1

| Feature | Now | Suggested |
|---|---|---|
| Debt ratio | 0.17 | 0.07 |
| Monthly income | 2,700 | 2,538 |
| Times late 90+ days | 7 | 0 |
| **Risk** | **79% (rejected)** | **6% (approved)** |

Dependency violation score 0.71 (line 1.80); features changed (sparsity) 1; standardized L1 distance 0.24.

### Realistic example 2: person #60, age 33, dependents: 0

| Feature | Now | Suggested |
|---|---|---|
| Credit-card use (ratio) | 1.00 | 1.02 |
| Debt ratio | 0.00 | 0.13 |
| Monthly income | 2,912 | 2,349 |
| Times late 90+ days | 5 | 0 |
| **Risk** | **66% (rejected)** | **10% (approved)** |

Dependency violation score 0.85 (line 1.80); features changed (sparsity) 1; standardized L1 distance 0.32.

### Realistic example 3: person #18, age 54, dependents: 1

| Feature | Now | Suggested |
|---|---|---|
| Times late 30-59 days | 7 | 0 |
| Monthly income | 3,324 | 2,668 |
| **Risk** | **64% (rejected)** | **5% (approved)** |

Dependency violation score 0.66 (line 1.80); features changed (sparsity) 1; standardized L1 distance 0.32.

### Realistic example 4: person #38, age 39, dependents: 1

| Feature | Now | Suggested |
|---|---|---|
| Credit-card use (ratio) | 0.96 | 0.93 |
| Times late 30-59 days | 5 | 0 |
| Debt ratio | 0.35 | 0.75 |
| Monthly income | 6,050 | 5,317 |
| **Risk** | **51% (rejected)** | **8% (approved)** |

Dependency violation score 0.46 (line 1.80); features changed (sparsity) 1; standardized L1 distance 0.35.

Honest note: even the most realistic suggestions mostly say "have fewer past late payments", which a person cannot undo, and the small income changes are random side effects of the decoder, not advice.
