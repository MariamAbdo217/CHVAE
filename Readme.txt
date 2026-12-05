Dependency-Aware Counterfactual Explanations for Tabular Data
Advanced Machine Learning, Fall 2026
Mariam Aref and Mariam Hassan

Code: https://github.com/MariamAbdo217/CHVAE


WHAT THIS PROJECT DOES
----------------------
We start from C-CHVAE (Pawelczyk, Broelemann and Kasneci, 2020), which finds
counterfactuals for a tabular classifier: the smallest change that turns a
"rejected" person into an "accepted" one. We ported it from TensorFlow 1 to
TensorFlow 2 and added a check on feature relationships. A graph attention
network (GAT) learns how each feature relates to the others and gives every
counterfactual a dependency score. The main variants are:

  baseline   plain C-CHVAE
  filter     drop counterfactuals whose score is above the pass line
  rank       keep all, but prefer the ones with better scores
  action     like filter, and past history (late payments) is not changed
  topk       top 3 counterfactuals per person
  diverse    3 counterfactuals that differ from each other

Datasets: a synthetic credit dataset with a known set of true rules,
Give Me Some Credit (GMSC) and HELOC.
All results in the report, slides and website come from runs of this code.
Learned dependencies are statistical, not causal.


WHAT IS IN THE REPOSITORY
-------------------------
code_tf2/                   our TensorFlow 2 code (everything below runs from here)
  run_baseline.py           main script: trains, searches counterfactuals, scores them
  run_final.ps1             the final batch of experiments (Windows PowerShell)
  make_figures.py           draws every result figure from the saved results
  demo.ipynb                the demo notebook (loads saved models, shows people)
  llm_explain.py            optional: rewrites template explanations with an LLM,
                            then checks the numbers and directions
  results_final/            final results for synthetic, gmsc, heloc, synthetic_mlp
  results_final/*/models/   saved model weights (about 6 MB in total)
  results_seeds/            results for the extra seeds (1 and 2)
  results_m2_*, results_overnight/   earlier milestone runs
  test_*.py                 unit tests
code/, code_original_run/   original TensorFlow 1 code from the C-CHVAE authors
data/                       all data (about 44 MB), see DATA below
preprocessing/, slides/     helper files


INSTALL
-------
Tested on Windows 10/11 (64-bit) with Python 3.11. It runs on a normal laptop
CPU, no GPU is needed.

  1. Get the code:
       git clone https://github.com/MariamAbdo217/CHVAE
       cd CHVAE
     (or unzip the code folder and open a terminal inside it)

  2. Create an environment and install the packages:
       python -m venv .venv
       .venv\Scripts\activate
       python -m pip install -r requirements.txt

     requirements.txt pins these versions:
       tensorflow 2.15.0, tensorflow-probability 0.23.0, numpy 1.26.4,
       scipy, pandas, scikit-learn, tqdm, h5py, matplotlib, joblib, pytest
     For the demo notebook also install:
       python -m pip install ipykernel notebook
     Only for the optional local LLM rewriter (Hugging Face backend):
       python -m pip install transformers torch accelerate

  3. Go into the code folder (all commands below start there):
       cd code_tf2


HOW TO RUN
----------
A. The demo (fastest, uses the saved models)
     Open code_tf2/demo.ipynb in VS Code or Jupyter, choose the .venv kernel
     and run the cells from top to bottom. It loads the saved classifier and
     results, shows what a person is rejected for, what plain C-CHVAE
     suggests, what the dependency check says, and the final suggestion.
     It takes well under a minute.

B. Redraw all figures from the saved results (about a minute)
       python make_figures.py
     Figures are written to results_final/figures (PNG and PDF).

C. Run one experiment from scratch, for example the synthetic data:
       python run_baseline.py --data synthetic --dep_model gat_full ^
         --methods baseline,filter,rank,action,topk,diverse ^
         --out_dir results_final\synthetic --seed 619 --max_step 100
     --data can be synthetic, gmsc or heloc. --clf mlp uses a small neural
     network classifier instead of logistic regression.
     This trains the C-CHVAE, the classifier and the GAT, so it takes
     longer than A and B.

D. Rerun every final experiment (long, several hours on our laptop):
       powershell -ExecutionPolicy Bypass -File .\run_final.ps1
     Results go to results_final\<dataset>\. Results can differ slightly
     between runs with the same seed (we saw HELOC filter coverage of 95.6%
     and 90.0% on two runs), so small differences from the reported numbers
     are expected.

E. Optional: LLM wording of the explanations
       python llm_explain.py --in results_final\synthetic\explanations_synthetic_gat_full_action.txt --backend mock
     Backends: mock (no model, for testing), hf (local Hugging Face model),
     gemini (needs your own API key in the GEMINI_API_KEY environment
     variable, or in a file code_tf2/gemini_key.txt). Every rewritten text is
     checked: if it has a wrong number, a wrong direction or a missing
     feature, it is retried up to 3 times and then replaced by the template
     text. The output file name has "explanations_llm_" instead of
     "explanations_". The explanations in the demo and report come from
     templates; the LLM version was run only on the first three synthetic
     people.

F. Tests
       python -m pytest -q


DATA
----
All data needed is inside data/ (about 44 MB, under the 100 MB limit):
  data/synthetic_data/   synthetic credit data and its true graph (generated by
                         data/synthetic_data/synthetic_credit.py, seed 0, 20,000 rows)
  data/givme/            Give Me Some Credit
                         https://www.kaggle.com/c/GiveMeSomeCredit/data
  data/heloc/            HELOC (10,459 rows, 23 predictors)
                         https://huggingface.co/datasets/mstz/heloc


MODEL WEIGHTS
-------------
Saved in code_tf2/results_final/<dataset>/models/ (about 6 MB in total):
the classifier (.joblib), the C-CHVAE checkpoint and the GAT settings.
The C-CHVAE has to be trained per dataset, there are no pretrained weights
from the original authors. The demo loads the saved classifier and saved
counterfactual results; to retrain the generator use run_baseline.py (C above).


SEEDS AND SPLITS
----------------
Main seed 619, extra seeds 1 and 2. Train, validation and test rows are split
once. The dependency graph and the pass line (95th percentile of validation
rows) use only training and validation data. The test rows are used only for
the final numbers. Tables report the mean over the three seeds.


REFERENCES
----------
Pawelczyk, Broelemann, Kasneci. Learning Model-Agnostic Counterfactual
Explanations for Tabular Data. The Web Conference 2020.
Original code: https://github.com/MartinPawelczyk/c-chvae