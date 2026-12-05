# Environmental basic public service efficiency in Chinese cities

Public code and reference outputs for the reconstructed spatial Durbin models and spatial Markov sensitivity checks.

## Run the analysis

Use Python 3.10 or later. From this folder, install dependencies and run the analysis.

```sh
python -m pip install -r requirements.txt
python code/run_robustness.py
```

Place the inputs listed in [the input guide](inputs/README.md) in the inputs folder before running the analysis. New results are written to `outputs/`. The existing results in `reference_outputs/` allow comparison across runs. Small numerical differences can arise across software versions.

## Coverage

- The SDM outputs cover EBS, EC, and TC, including the reconstructed baseline, alternative spatial weights, lagged covariates, and the complete-case analysis. The baseline uses 238 cities and 4,998 observations. These outputs support Tables 5–7.
- The spatial Markov output contains sensitivity summaries for two weight matrices and two classification rules. It supports Table 8.
- The Table 2B reference CSV contains descriptive statistics for the five covariates.
- This release covers these analyses on reconstructed inputs. Reproduction of the original efficiency scores, historical spatial Markov estimates, and the Table 4 diagnostic statistics is outside its current coverage. The diagnostic statistics still require traceable estimation output.

The source datasets are distributed separately, subject to their applicable access and redistribution terms.
