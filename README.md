# causal-inference-toolkit

A small, opinionated library for causal inference on observational data. Started while reading Pearl's *Causality* and Hernan & Robins's *Causal Inference: What If*. The goal: reproduce the same identification + estimation + refutation loop that DoWhy popularised, but trim the dependency tree and make the primitives easier to read.

## Quick start (runs offline)

No keys, no downloads, no GPU. The smoke simulates a confounded SCM with a known true ATE of 2.0, runs back-door identification, three estimators, and two refutation tests, then checks every estimate lands near the truth. Core deps are numpy, pandas, scikit-learn, scipy, networkx, pyyaml (econml/statsmodels are optional; the toolkit falls back to built-in numpy/sklearn estimators when they are absent).

```bash
pip install -r requirements.txt
python examples/smoke.py          # or: make smoke
```

Real output:

```
==================================================================
causal-inference-toolkit :: offline smoke
==================================================================
simulated SCM: n=3000, true ATE = 2.0000
naive diff-in-means (biased, no adjustment) = 2.6213

[identify] back-door criterion satisfied
           adjustment set Z = ['x1', 'x2']
           E[Y|do(T)] = sum_z E[Y|T,Z=z] P(Z=z), with Z = ['x1', 'x2']

[estimate] adjusting for Z, target true ATE = 2.0000
  [OK  ] [regression] ATE = 2.0220  (SE = 0.0383)  95% CI = [1.9582, 2.1090]   |err|=0.0220
  [OK  ] [ipw-stab] ATE = 2.0237  (SE = 0.0417)  95% CI = [1.9494, 2.1171]   |err|=0.0237
  [OK  ] [dml-linear-fallback] ATE = 2.0176  (SE = 0.0414)  95% CI = [1.9364, 2.0987]   |err|=0.0176

[refute]   probing the regression estimate
  [placebo] PASS  orig=2.0220 -> new=-0.0019  p=0.000  (placebo mean=-0.0019 sd=0.0367 over 30 draws)
  [random_common_cause] PASS  orig=2.0220 -> new=2.0220  (mean over 20 added covariates)

==================================================================
RESULT: PASS - all estimators near true ATE, refuters happy
==================================================================
```

The naive difference in means is biased (2.62); adjusting for the back-door set {x1, x2} recovers the true 2.0 across all three estimators. Run the test suite with `pytest -q` (20 tests).

## Problem

Most ML libraries answer prediction questions. A causal-inference library answers a different question: if I were to *intervene* on `T`, what happens to `Y`? That requires:

1. A graph (or set of assumptions) connecting treatments, outcomes, confounders, and instruments.
2. An identification step that reduces the causal estimand to something estimable from the observed joint distribution.
3. An estimator that produces a number for the identified expression.
4. Refutation tests that probe how robust the number is to the assumptions you just made.

This repo bundles those four steps behind a small API.

## What's in the box

**Identification (`src/identify.py`)**
- back-door adjustment via the back-door criterion on a `networkx` DAG
- front-door adjustment when a mediator separates `T` from `Y`
- instrumental variable identification (IV) using the standard Wald form

**Estimation (`src/estimators/`)**
- `regression.py`  outcome regression / G-computation
- `psm.py`         propensity-score matching (1-NN, calliper)
- `ipw.py`         inverse-probability-weighting with stabilised weights
- `dr.py`          doubly-robust (AIPW)
- `dml.py`         double machine learning; wraps `econml.dml.LinearDML` when installed, otherwise a built-in cross-fitted partialling-out estimator (numpy + sklearn)

All estimators take a `pandas.DataFrame` and a small spec (`treatment`, `outcome`, `confounders`) and return an `EstimateResult` with point + std-err + a `summary()`.

**Refutation (`src/refute.py`)**
- placebo treatment (replace `T` with random noise; expected ATE = 0)
- random common cause (add an unrelated covariate; ATE should not move)
- data subset (re-estimate on a 70 % bootstrap; ATE should be stable)

**Sensitivity (`src/sensitivity.py`)**
- Rosenbaum bounds for matched estimates (Gamma sweep)
- VanderWeele/Ding E-value for risk-ratio-style estimates

**API (`src/api/main.py`)**
A small FastAPI app with `POST /identify`, `POST /estimate`, `POST /refute`. Useful when this thing has to live behind a workflow service.

## Examples

Three notebooks under `examples/`:

1. `simulated_ate.ipynb`     synthetic linear DGP with a known ATE; sanity check that all estimators land near 2.0.
2. `lalonde_nsw.ipynb`       LaLonde (1986) NSW jobs-training program; Dehejia-Wahba subset. Headline: PSM and DR estimates land near the experimental benchmark of about \$1700-\$1800.
3. `instrumental_variable.ipynb`   simulated IV setup with unobserved confounding. OLS is biased, IV recovers the true effect.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Linux/macOS
# .venv\Scripts\activate.bat         # Windows
pip install -r requirements.txt      # core only: numpy/pandas/sklearn/scipy/networkx/pyyaml
# editable install so `python -m src.run_pipeline` works without PYTHONPATH gymnastics:
pip install -e .
pytest -q
```

To pull in the optional backends (econml for DML, statsmodels for exact 2SLS std errors, the FastAPI service, notebook deps):

```bash
pip install -e ".[full]"
```

## Run the API

```bash
uvicorn src.api.main:app --reload --port 8000
```

or via docker-compose:

```bash
docker-compose up --build
```

## Tests

```bash
pytest tests/ -v
```

`tests/test_estimators.py` checks every estimator on a synthetic DGP with a known ATE = 2.0; tolerances are loose because finite samples but they're tight enough to catch sign flips. `tests/test_iv.py` covers Wald and 2SLS in the presence of an unobserved confounder. `tests/test_dag_identify.py` exercises back-door, front-door, and IV identification on hand-built DAGs. `tests/test_sensitivity_refute.py` covers Rosenbaum bounds, E-value, and the three refuters.

## Architecture

```
            +-------------+      identify       +-----------+
   DAG -->  | identify.py |  ----------------->  | Estimand  |
            +-------------+                      +-----+-----+
                                                       |
                                                       v
            +-------------+      ATE, SE, CI     +-----------+
  data ->   | estimators/ |  ----------------->  | Estimate  |
            +-------------+                      +-----+-----+
                                                       |
                                                       v
            +-------------+      pass / fail     +-----------+
            |  refute.py  |  ----------------->  | Refute    |
            +-------------+                      +-----------+
```

Run the whole pipeline from the CLI:

```bash
python -m src.run_pipeline --config configs/default.yaml --data my_data.csv
```

## Project structure

```
.
|- src/
|  |- dag.py             # CausalDAG (networkx wrapper)
|  |- identify.py        # back-door / front-door / IV
|  |- estimators/        # regression / psm / ipw / dr / dml / iv
|  |- refute.py          # placebo / random common cause / subset
|  |- sensitivity.py     # Rosenbaum bounds, E-value
|  |- pipeline.py        # config-driven driver
|  |- run_pipeline.py    # CLI entry point
|  +- api/main.py        # FastAPI app
|- tests/                # pytest suite
|- examples/             # 3 example notebooks
|- configs/              # YAML configs
|- deploy/Dockerfile     # multi-stage prod image
+- ci/test.yml.example   # CI workflow example
```

## References

- Pearl, J. (2009). *Causality*, 2nd ed.
- Hernan, M. and Robins, J. (2020). *Causal Inference: What If*.
- LaLonde, R. (1986). Evaluating the Econometric Evaluations of Training Programs.
- Dehejia, R. and Wahba, S. (1999). Causal Effects in Nonexperimental Studies.
- Sharma, A. and Kiciman, E. (2020). DoWhy: An End-to-End Library for Causal Inference.
- Chernozhukov et al. (2018). Double/Debiased Machine Learning.

## License

MIT.
