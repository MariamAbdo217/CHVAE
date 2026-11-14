# =====================================================================================
# make_givme.py: turns the raw Kaggle file cs-training.csv into the 5 files the project reads
# -------------------------------------------------------------------------------------
# Input : data/givme/cs-training.csv            (150,000 people, from Kaggle "Give Me Some Credit")
# Output: data/givme/give_me_x.csv              8 FREE features (the ones a counterfactual may change)
#         data/givme/give_me_x_c.csv            2 FIXED features: age, NumberOfDependents
#         data/givme/give_me_y.csv              the label: 1 = serious delinquency (the bank rejects)
#         data/givme/give_me_types.csv          the type of each free feature (pos or count)
#         data/givme/give_me_types_c.csv        the type of each fixed feature
# The CSVs have NO header row, because Helpers.read_data reads every row as numbers.
#
# Run from the CHVAE folder:   python preprocessing/make_givme.py
# =====================================================================================
import os
import numpy as np
import pandas as pd

folder = os.path.join('data', 'givme')

# ---- 1. Read the raw file. Its first column is just a row number, so it becomes the index ----
df = pd.read_csv(os.path.join(folder, 'cs-training.csv'), index_col=0)
print(f'raw data: {df.shape[0]} rows, {df.shape[1]} columns')
print('missing values per column:', {k: v for k, v in df.isna().sum().items() if v})

# ---- 2. Drop people with a missing value (MonthlyIncome or NumberOfDependents) ----
df = df.dropna()
print(f'after dropping rows with missing values: {df.shape[0]} rows')

# ---- 3. The 8 free features, in the order the whole project uses ----
FREE = ['RevolvingUtilizationOfUnsecuredLines',    # pos   (share of credit limit used)
        'NumberOfTime30-59DaysPastDueNotWorse',    # count
        'DebtRatio',                               # pos
        'MonthlyIncome',                           # pos
        'NumberOfOpenCreditLinesAndLoans',         # count
        'NumberOfTimes90DaysLate',                 # count
        'NumberRealEstateLoansOrLines',            # count
        'NumberOfTime60-89DaysPastDueNotWorse']    # count
TYPES = ['pos', 'count', 'pos', 'pos', 'count', 'count', 'count', 'count']
FIXED = ['age', 'NumberOfDependents']

X = df[FREE].copy()

# ---- 4. 'pos' features: values below 0.0001 become 0.0001 ----
# The VAE models a pos feature with a log-normal distribution, which needs strictly positive values.
for col, t in zip(FREE, TYPES):
    if t == 'pos':
        n = int((X[col] < 0.0001).sum())
        X[col] = X[col].clip(lower=0.0001)
        print(f'{col}: {n} values raised to 0.0001')

# ---- 5. Save the 5 files ----
X.to_csv(os.path.join(folder, 'give_me_x.csv'), header=False, index=False)
df[FIXED].to_csv(os.path.join(folder, 'give_me_x_c.csv'), header=False, index=False)
df['SeriousDlqin2yrs'].to_csv(os.path.join(folder, 'give_me_y.csv'), header=False, index=False)
with open(os.path.join(folder, 'give_me_types.csv'), 'w') as f:
    f.write('type,dim,nclass\n' + ''.join(f'{t},1,\n' for t in TYPES))
with open(os.path.join(folder, 'give_me_types_c.csv'), 'w') as f:
    f.write('type,dim,nclass\ncount,1,\ncount,1,\n')

# ---- 6. Checks: these must match the Milestone 1 numbers ----
print('\nCHECKS (expected values in brackets)')
print(f'  rows: {len(X)}   [120269]')
print(f'  share of label 1: {df["SeriousDlqin2yrs"].mean():.6f}   [0.069486]')
print(f'  DebtRatio range: {X["DebtRatio"].min():g} .. {X["DebtRatio"].max():g}   [0.0001 .. 61106.5]')
print(f'\nsaved 5 files in {folder}')
