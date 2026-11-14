"""
Synthetic credit dataset with a KNOWN dependency graph (ground truth).

Used to test Milestone 2:
  - graph learning (DirectLiNGAM vs DAG-GNN vs ...) against the true graph,
  - the dependency model (linear vs GAT) against the true equations,
  - counterfactual dependency violations measured with the TRUE equations.

Two versions:
  clean     : all variables continuous, purely additive noise.
              Best for testing graph recovery (matches the assumptions of
              DirectLiNGAM / NOTEARS / DAG-GNN).
  realistic : count variables rounded and clipped at 0, utilization clipped,
              like the real credit data. Use it for the full CF pipeline.

Noise is non-Gaussian (uniform), so DirectLiNGAM's identifiability
assumption holds on the linear parts - a fair comparison.

Usage:
    python synthetic_credit.py               # writes CSVs + ground truth files
    from synthetic_credit import generate, true_expected, dependency_violation
"""
import numpy as np
import pandas as pd

FEATURES = [
    "age",
    "monthly_income",
    "num_dependents",
    "open_credit_lines",
    "debt_ratio",
    "revolving_utilization",
    "times_late_30_59",
    "times_late_60_89",
    "times_late_90",
    "real_estate_loans",
]
COUNT_FEATURES = [
    "num_dependents", "open_credit_lines", "times_late_30_59",
    "times_late_60_89", "times_late_90", "real_estate_loans",
]

# (parent, child, type, description)
EDGES = [
    ("age", "monthly_income", "nonlinear", "inverted U: income peaks around age 48"),
    ("age", "num_dependents", "nonlinear", "inverted U: dependents peak around age 40"),
    ("age", "open_credit_lines", "linear", "+0.08 lines per year of age"),
    ("monthly_income", "open_credit_lines", "linear", "+0.8 lines per 1,000 income"),
    ("monthly_income", "debt_ratio", "nonlinear", "1200 / income: debt ratio falls as income rises, steeply at low income"),
    ("num_dependents", "debt_ratio", "linear", "+0.05 per dependent"),
    ("debt_ratio", "revolving_utilization", "nonlinear", "S-curve (sigmoid) centred at debt ratio 0.4"),
    ("open_credit_lines", "revolving_utilization", "linear", "-0.025 per open line (more credit spreads the balance)"),
    ("revolving_utilization", "times_late_30_59", "nonlinear", "cubic: 3 * utilization^3, late payments explode at high utilization"),
    ("times_late_30_59", "times_late_60_89", "linear", "0.5 x the 30-59 count"),
    ("times_late_60_89", "times_late_90", "linear", "0.6 x the 60-89 count"),
    ("revolving_utilization", "times_late_90", "nonlinear", "threshold: 4 * max(0, utilization - 0.7)"),
    ("monthly_income", "real_estate_loans", "linear", "+0.25 loans per 1,000 income"),
]

# Noise standard deviation per variable (noise is uniform, rescaled to this std)
NOISE_STD = {
    "monthly_income": 500.0,
    "num_dependents": 0.5,
    "open_credit_lines": 1.5,
    "debt_ratio": 0.05,
    "revolving_utilization": 0.08,
    "times_late_30_59": 0.4,
    "times_late_60_89": 0.3,
    "times_late_90": 0.3,
    "real_estate_loans": 0.4,
}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _expected(name, v):
    """Noise-free value of `name` given its parents' values in dict/DataFrame v."""
    if name == "monthly_income":
        return 2000 + 6000 * np.exp(-((v["age"] - 48) / 15) ** 2)
    if name == "num_dependents":
        return 0.3 + 2.2 * np.exp(-((v["age"] - 40) / 10) ** 2)
    if name == "open_credit_lines":
        return 2 + 0.08 * v["age"] + 0.0008 * v["monthly_income"]
    if name == "debt_ratio":
        return 1200 / v["monthly_income"] + 0.05 * v["num_dependents"]
    if name == "revolving_utilization":
        return 0.25 + 0.9 * _sigmoid(6 * (v["debt_ratio"] - 0.4)) - 0.025 * v["open_credit_lines"]
    if name == "times_late_30_59":
        return 0.2 + 3.0 * v["revolving_utilization"] ** 3
    if name == "times_late_60_89":
        return 0.5 * v["times_late_30_59"]
    if name == "times_late_90":
        return 0.6 * v["times_late_60_89"] + 4 * np.maximum(0, v["revolving_utilization"] - 0.7)
    if name == "real_estate_loans":
        return 0.3 + 0.00025 * v["monthly_income"]
    raise ValueError(f"{name} has no parents")


def _noise(rng, n, std):
    # uniform on [-a, a] has std a / sqrt(3)
    a = std * np.sqrt(3)
    return rng.uniform(-a, a, n)


def generate(n=20000, seed=0, realistic=False, target_default_rate=0.15):
    """Sample n rows. Returns a DataFrame with FEATURES + 'default' (1 = default/reject)."""
    rng = np.random.default_rng(seed)
    v = {"age": rng.uniform(21, 80, n)}
    for name in FEATURES[1:]:  # FEATURES is in topological order
        x = _expected(name, v) + _noise(rng, n, NOISE_STD[name])
        if realistic:
            if name in COUNT_FEATURES:
                x = np.clip(np.round(x), 0, None)
            if name == "revolving_utilization":
                x = np.clip(x, 0, 1.5)
            if name == "monthly_income":
                x = np.clip(x, 500, None)
        v[name] = x
    df = pd.DataFrame(v)[FEATURES]
    if realistic:
        df["age"] = np.round(df["age"])

    # Label: logistic model of default risk (not part of the feature graph)
    logit_wo_intercept = (
        0.8 * df["times_late_90"] + 0.5 * df["times_late_60_89"]
        + 0.3 * df["times_late_30_59"] + 2.5 * df["revolving_utilization"]
        + 1.5 * df["debt_ratio"] - 0.02 * (df["age"] - 45)
    )
    # pick the intercept so the default rate is about target_default_rate
    lo, hi = -50.0, 50.0
    for _ in range(100):  # bisection on the mean default probability
        b = (lo + hi) / 2
        if _sigmoid(b + logit_wo_intercept).mean() > target_default_rate:
            hi = b
        else:
            lo = b
    p = _sigmoid(b + logit_wo_intercept)
    df["default"] = (rng.uniform(size=n) < p).astype(int)
    return df


def true_adjacency():
    """A[i, j] = 1 means FEATURES[i] -> FEATURES[j]."""
    idx = {f: i for i, f in enumerate(FEATURES)}
    A = np.zeros((len(FEATURES), len(FEATURES)), dtype=int)
    for p, c, _, _ in EDGES:
        A[idx[p], idx[c]] = 1
    return A


def true_expected(df):
    """Noise-free expected value of every child feature given its (actual) parents.
    Returns a DataFrame with one column per feature that has parents."""
    children = [f for f in FEATURES if f != "age"]
    return pd.DataFrame({c: _expected(c, df) for c in children}, index=df.index)


def dependency_violation(df):
    """TRUE dependency score: |actual - expected| / noise_std per child, and the max.
    Use this to check counterfactuals against the real rules.
    Real (clean) data stays below ~1.73 (uniform noise bound); above ~3 is a clear violation."""
    exp = true_expected(df)
    z = pd.DataFrame({c: (df[c] - exp[c]).abs() / NOISE_STD[c] for c in exp.columns})
    z["max_score"] = z.max(axis=1)
    return z


if __name__ == "__main__":
    import os
    out = os.path.dirname(os.path.abspath(__file__))
    for realistic, tag in [(False, "clean"), (True, "realistic")]:
        df = generate(n=20000, seed=0, realistic=realistic)
        df.to_csv(os.path.join(out, f"synthetic_credit_{tag}.csv"), index=False)
        print(f"{tag}: {len(df)} rows, default rate {df['default'].mean():.3f}")
    pd.DataFrame(true_adjacency(), index=FEATURES, columns=FEATURES).to_csv(
        os.path.join(out, "true_adjacency.csv"))
    pd.DataFrame(EDGES, columns=["parent", "child", "type", "description"]).to_csv(
        os.path.join(out, "true_edges.csv"), index=False)
    print("wrote true_adjacency.csv, true_edges.csv")
