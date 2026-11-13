import numpy as np
import Helpers

# Folder with the Give Me Some Credit files (we run from inside code_tf2, so ../data)
d = "../data/givme/"

# 1. Read the free features (x) and the "types" file that says
#    what kind each column is (real, pos, count, cat...)
data, types_dict, n_samples = Helpers.read_data(d + "give_me_x.csv", d + "give_me_types.csv")

# 2. Read the conditioning features (the ones the counterfactual search should NOT change)
data_c, types_dict_c, _ = Helpers.read_data(d + "give_me_x_c.csv", d + "give_me_types_c.csv")

# 3. Read the labels (0 or 1) and make them a column
y = np.loadtxt(d + "give_me_y.csv", delimiter=",").reshape(-1, 1)

print("free features:", data.shape)
print("conditioning features:", data_c.shape)
print("labels:", y.shape, "| share of label 1:", y.mean())

# 4. Split into train/test, normalize, and train the classifier
ncf, clf, out, clf_ar, grid = Helpers.Read_Split_Data(
    0.01, "RLinearR", data, data_c, y, types_dict, types_dict_c, normalization=True)

print("test points the classifier predicts as 1 (need a counterfactual):", ncf)
print("best classifier settings:", grid.best_params_)