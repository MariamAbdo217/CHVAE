# =====================================================================================
# make_heloc.py: turns the raw FICO file heloc_dataset_v1.csv into the files the project reads
# -------------------------------------------------------------------------------------
# Same steps as preprocessing/Preprocessing_Heloc.ipynb:
#   1. drop 3 columns that are mostly missing
#   2. keep only people with NO negative value (HELOC uses -7, -8, -9 for "missing / not applicable")
#   3. add 1 to every value (so nothing is 0)
#   4. label: RiskPerformance Bad = 1 (rejected), Good = 0
#   5. 3 FIXED features (ExternalRiskEstimate, MSinceOldestTradeOpen, AverageMInFile), 17 FREE features
#
# Input : data/heloc/heloc_dataset_v1.csv
# Output: data/heloc/heloc_x.csv     17 free features   (no header row)
#         data/heloc/heloc_x_c.csv   3 fixed features   (no header row)
#         data/heloc/heloc_y.csv     label              (no header row)
#         data/heloc/heloc_types.csv, heloc_types_c.csv   type of each column (all 'count': whole numbers >= 1)
#
# Run from the CHVAE folder:   python preprocessing/make_heloc.py
# =====================================================================================
import os
import pandas as pd

folder = os.path.join('data', 'heloc')
df = pd.read_csv(os.path.join(folder, 'heloc_dataset_v1.csv'))
print(f'raw data: {df.shape[0]} rows, {df.shape[1]} columns')

# ---- 1. drop the 3 mostly-missing columns (same as the notebook) ----
df = df.drop(columns=['MSinceMostRecentDelq', 'MSinceMostRecentInqexcl7days', 'NetFractionInstallBurden'])

# ---- 2. label as a number, then keep only rows where every feature is >= 0 ----
df['RiskPerformance'] = df['RiskPerformance'].map({'Good': 0, 'Bad': 1})
features = [c for c in df.columns if c != 'RiskPerformance']
df = df[(df[features] >= 0).all(axis=1)]
print(f'after removing rows with negative (missing) codes: {df.shape[0]} rows')

# ---- 3. +1 on every feature ----
df[features] = df[features] + 1

# ---- 4. fixed vs free features ----
FIXED = ['ExternalRiskEstimate', 'MSinceOldestTradeOpen', 'AverageMInFile']
FREE = [c for c in features if c not in FIXED]

# ---- 5. save ----
df[FREE].to_csv(os.path.join(folder, 'heloc_x.csv'), header=False, index=False)
df[FIXED].to_csv(os.path.join(folder, 'heloc_x_c.csv'), header=False, index=False)
df['RiskPerformance'].to_csv(os.path.join(folder, 'heloc_y.csv'), header=False, index=False)
with open(os.path.join(folder, 'heloc_types.csv'), 'w') as f:
    f.write('type,dim,nclass\n' + 'count,1,\n' * len(FREE))
with open(os.path.join(folder, 'heloc_types_c.csv'), 'w') as f:
    f.write('type,dim,nclass\n' + 'count,1,\n' * len(FIXED))

# ---- 6. checks (expected values in brackets, from the notebook) ----
print('\nCHECKS (expected values in brackets)')
print(f'  rows: {len(df)}   [8291]')
print(f'  free features: {len(FREE)}   [17],  fixed features: {len(FIXED)}   [3]')
print(f'  smallest value: {df[features].values.min()}   [1]')
print(f'  share of label 1 (Bad): {df["RiskPerformance"].mean():.4f}')
print('  free feature order:', ', '.join(FREE))
print(f'\nsaved files in {folder}')
