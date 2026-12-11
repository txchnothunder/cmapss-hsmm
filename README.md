# C-MAPSS Health Stages: HMM, HSMM and Branching HMM

Data 275P final project (Fall 2026). Team: Anthony Ko, Ashley Wong, Ethan Wong.

We model each turbofan engine in NASA's C-MAPSS dataset as moving through hidden health stages, learned without labels using our own EM implementation. We use the stages to predict remaining useful life (RUL) with uncertainty.

## Models (all in `src/`)

1. `baseline.py`: Gaussian mixture model that ignores time order (comparison baseline).
2. `hmm.py`: left-to-right HMM, diagonal Gaussian emissions over 14 sensors, EM with log-space forward-backward. Every training engine starts in stage 1 and ends in the last stage, and the last stage has an exit probability so it has a finite length.
3. `hsmm.py`: left-to-right hidden semi-Markov model. Stage durations are learned by an exact M-step (a truncated Gaussian-shaped duration table fit by Newton's method). It is warm-started from the fitted HMM, so its training likelihood is never worse than the HMM's.
4. `branching.py`: mixture of two left-to-right HMMs, one per fault path. Each engine is softly assigned to a branch by EM. This is a simplification of a true branching model, since the branch is chosen at the start rather than splitting after a shared healthy stage.

RUL prediction (`predict.py`): the model estimates the current stage (and for the HSMM, the time already spent in it) from the data seen so far, then samples the remaining stage durations to get a distribution over RUL. We report the sample mean as the point prediction and the 5th to 95th percentile as a 90 percent interval. Predictions are clipped at 125 cycles by default (`--cap`), the usual convention for C-MAPSS, because sensors barely move early in life.

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the C-MAPSS files (train_FD00X.txt, test_FD00X.txt, RUL_FD00X.txt) from the NASA Prognostics Data Repository and put them in `data/`. The data folder is git-ignored.

## Running

```
python scripts/synthetic_check.py
python scripts/run_model.py --subset FD001 --model hmm
python scripts/run_model.py --subset FD001 --model hsmm
python scripts/run_model.py --subset FD001 --model branching
python scripts/compare_models.py --subset FD001 --stages 3 4 5 6 7
bash scripts/run_all.sh
```

Each run writes a JSON file and figures to `results/`: the EM objective curve, stage posteriors for one engine, and predicted against true RUL with intervals. `compare_models.py` reports held-out validation log-likelihood per cycle for the GMM, HMM, HSMM and branching HMM across numbers of stages.

`synthetic_check.py` samples engines from an HMM and an HSMM with known parameters, refits them, checks that the log-likelihood never decreases, and compares learned parameters, RUL error and interval coverage against the truth.

## Saving your work to GitHub

```
bash scripts/sync.sh "short message about what changed"
```

This commits everything, shows the commits that would be sent, and asks before uploading. The first run also sets up the repo and asks for the GitHub URL.

## Code credits

All EM, forward-backward and HSMM code in `src/` is written by the team. Libraries used: NumPy, SciPy, pandas, scikit-learn (GMM baseline and k-means initialization), matplotlib.
