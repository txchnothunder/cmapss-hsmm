# Project Handoff for Data 275P Final Project (C-MAPSS, HMM / HSMM / Branching HMM)

This file is written for two readers. Teammates can read it to catch up fast. An AI assistant in a fresh chat can ingest it as full context. Everything below is a snapshot from Thursday Dec 10, 2026.

## Instructions for an AI assistant reading this file

- Treat the numbers in this file as copied from the saved results JSON files in the repo under results/. If you need an exact value that is not here, ask the user to paste the JSON.
- Do not invent results, citations, or code you have not seen. Files that were not reviewed are listed in the section on open risks. Ask for them before making claims about them.
- The user's code was written with help from an AI assistant. Any report or Gradescope text must say so plainly and follow the course policy on AI assistance.
- Keep explanations simple and direct. The team members are graduate students in statistics or related programs.

## 1. The assignment

Course is Data 275P (CS275P style probabilistic models) at UC Irvine, Fall 2026. The final project is a generative model project, worth 40 percent of the course grade. The proposal (15 percent) is already submitted. The final technical report (25 percent) is due Fri Dec 11, 2026 at 11:59pm on Gradescope.

There are two separate Gradescope assignments, both due at the same time.

1. A web form with the team members, the contribution of each person, implementation details (references for any reused code, a summary of what the code does, the programming language), and a link sharing the code with course staff.
2. A PDF technical report of about 4 to 6 pages. The NeurIPS LaTeX style file with the preprint option is encouraged but not required. It must be a single PDF.

The report must include the following.

- A clear problem description and related work with references, plus a figure illustrating the models.
- A mathematically precise description of the models and learning algorithms.
- At least one plot of the learning objective (log-likelihood) against iterations.
- A visualization of the learned model structure, not only summary numbers. Examples are learned states, sampled data, and example predictions.

Only one team member submits each Gradescope assignment, and the group must be set correctly with the View or edit group option.

## 2. Team

Anthony Ko, Ashley Wong, Ethan Wong. Ethan has run all the experiments so far.

## 3. What the project is

Data is NASA C-MAPSS, a simulated turbofan engine degradation dataset. There are four subsets.

| Subset | Operating conditions | Fault modes | Train engines |
|---|---|---|---|
| FD001 | 1 | 1 | 100 |
| FD002 | 6 | 1 | 260 |
| FD003 | 1 | 2 | 100 |
| FD004 | 6 | 2 | 248 |

Each engine runs until failure in training. Test engines stop early and their true remaining useful life (RUL) is given. Each cycle records 3 operating settings and 21 sensors. We use 14 sensors (s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21).

The idea is to treat engine health as a hidden stage from healthy to near failure, learned without labels, then turn the stage estimate at the end of a test engine's data into a RUL prediction with uncertainty.

Models.

- Left-to-right HMM with 5 stages and one diagonal Gaussian per stage over the 14 sensors. Each cycle the engine stays or moves forward one stage. Every training engine must end in the final stage and then fail.
- Left-to-right HSMM with the same stages, but with explicit stage durations instead of a memoryless stay probability.
- Branching model. This is a simplified version. It is a mixture of two stage paths where the path is chosen at the start of each engine. It is not a split after a shared healthy stage. The report must describe it this way.
- A Gaussian mixture model is used as a baseline for held-out log-likelihood.

All learning is our own EM implementation in Python (numpy, scipy, pandas, scikit-learn). No outside model code was used.

Proposal references.

1. Saxena, Goebel, Simon, Eklund. Damage propagation modeling for aircraft engine run-to-failure simulation. PHM08, 2008. This introduces C-MAPSS and the PHM08 scoring function.
2. Dong and He. Hidden semi-Markov model-based methodology for multi-sensor equipment health diagnosis and prognosis. European Journal of Operational Research, 178(3), 2007.
3. Li, Ding, Sun. Remaining useful life estimation in prognostics using deep convolution neural networks. Reliability Engineering and System Safety, 172, 2018.

## 4. Repo layout

Repo is at https://github.com/txchnothunder/cmapss-hsmm (default branch main).

```
README.md, requirements.txt, .gitignore, PLAN.md
src/data.py        loading, per-subset normalization, 14-sensor selection, train/val split
src/metrics.py     RMSE, PHM08 score, interval coverage
src/common.py      shared Gaussian emission and EM helper functions
src/hmm.py         LeftToRightHMM
src/hsmm.py        LeftToRightHSMM
src/(branching)    branching model, see the repo for the exact file name
src/predict.py     RUL prediction with intervals
scripts/run_model.py        fit one model on one subset and write results
scripts/compare_models.py   held-out log-likelihood comparison across stage counts
scripts/synthetic_check.py  parameter recovery check on synthetic data
scripts/sync.sh             commit, pull, and push helper
results/           one JSON plus three PNGs per run (objective, stages, rul)
data/              ignored by git, download the C-MAPSS txt files here yourself
```

## 5. How to run

One-time setup.

```
python3 -m venv ~/venvs/cs-275p
source ~/venvs/cs-275p/bin/activate
pip install -r requirements.txt
```

Download the C-MAPSS files (train_FD00x.txt, test_FD00x.txt, RUL_FD00x.txt) into data/.

Run one model on one subset.

```
python scripts/run_model.py --subset FD001 --model hmm
python scripts/run_model.py --subset FD001 --model hsmm
python scripts/run_model.py --subset FD001 --model branching
```

Other scripts.

```
python scripts/compare_models.py --subset FD001 --stages 3 4 5 6 7
python scripts/synthetic_check.py
```

Save work to GitHub with `bash scripts/sync.sh "what you changed"`. It pulls first, shows the commits, and asks before pushing. Copy results/FD001_model_comparison.json somewhere before rerunning the comparison, because a new run overwrites it.

Rough timing on a MacBook Air. One FD003 branching run took about 45 seconds. The full batch for FD002 and FD004 finished in well under an hour.

## 6. Status

Done.

- Repo is on GitHub with all code and results pushed.
- All three models are run on all four subsets with K = 5 stages. Each run saved its objective plot, stage plot, and RUL plot in results/.
- Held-out log-likelihood comparison (GMM, HMM, HSMM, branching) is done for FD001 with 3 to 7 stages.
- A bug in the FD002 and FD004 per-condition normalization (integer sensor columns could not hold decimals) was fixed in src/data.py. FD001 and FD003 never used that code path.

Not done.

- Report draft and figures for the report.
- Gradescope form text.
- Sharing the repo with the instructor and TA.
- Run of scripts/synthetic_check.py on the user's machine.
- The checks listed in section 8.

## 7. Results (test set, K = 5 stages)

Test RMSE in cycles. Naive means always predicting the training mean.

| Subset | Naive | HMM | HSMM | Branching |
|---|---|---|---|---|
| FD001 | 41.6 | 23.5 | 23.2 | 21.4 |
| FD002 | 53.8 | 32.1 | 31.8 | 32.0 |
| FD003 | 41.4 | 30.7 | 30.7 | 25.1 |
| FD004 | 54.5 | 38.1 | 37.5 | 34.5 |

Coverage of the 90 percent prediction interval (target is 0.90).

| Subset | HMM | HSMM | Branching |
|---|---|---|---|
| FD001 | 0.88 | 0.79 | 0.89 |
| FD002 | 0.75 | 0.76 | 0.75 |
| FD003 | 0.76 | 0.78 | 0.82 |
| FD004 | 0.63 | 0.66 | 0.68 |

PHM08 score (lower is better). FD003 values for the HMM and HSMM are in the results JSON files and are not copied here.

| Subset | HMM | HSMM | Branching |
|---|---|---|---|
| FD001 | 1896 | 2637 | 1098 |
| FD002 | 17695 | 17763 | 19049 |
| FD003 | see JSON | see JSON | 3378 |
| FD004 | 20070 | 18494 | 14522 |

FD001 held-out validation log-likelihood per cycle (higher is better).

| Stages | GMM | HMM | HSMM | Branching |
|---|---|---|---|---|
| 3 | -14.74 | -13.97 | -13.97 | -12.80 |
| 4 | -14.19 | -13.25 | -13.25 | -12.31 |
| 5 | -13.91 | -12.60 | -12.60 | -11.83 |
| 6 | -13.43 | -12.32 | -12.31 | -11.46 |
| 7 | -13.18 | -12.07 | -12.07 | -11.19 |

What the results say.

- Every model beats the naive baseline on every subset.
- The branching model is best on FD001, FD003, and FD004, with the largest gains on the two-fault-mode subsets. On FD002 all three models are within about 0.3 cycles, which is a tie.
- The HSMM is only slightly better than the HMM on RMSE (at most 0.6 cycles) and ties it on held-out likelihood. Learning stage durations did not clearly matter. The HSMM is worse on PHM score for FD001 and its intervals are too narrow there.
- Interval coverage is under 90 percent almost everywhere and is worst on FD002 and FD004. Possible cause is that the intervals only reflect uncertainty inside a model that fits the six-condition data roughly. This has not been tested.
- Held-out likelihood is still rising at 7 stages, so the comparison does not pick a best stage count.
- FD001 has only one fault mode, so do not call the two branching paths fault modes there. Save that claim for FD003 and FD004, and even there it is not tested.
- All comparisons use a single train and validation split, so do not over-read small gaps.

## 8. Open risks and things to check

1. HSMM stopped after only 4 iterations on FD004 and after 7 on FD001. Open results/FD004_hsmm_K5_objective.png and confirm the log-likelihood only goes up. The HSMM starts from a fitted HMM with geometric durations, but its duration update uses a restricted family (a discretized Gaussian shaped distribution), so the first update could lower the likelihood slightly. If the stopping rule treats a small decrease as convergence, that would explain the early stop. If the curve dips, the report cannot claim the likelihood never decreases.
2. scripts/synthetic_check.py has not been run on the user's machine. It is the evidence that the EM code recovers known parameters, which the proposal promised.
3. The proposal reported 24.9 RMSE on FD001 for an HMM and showed four figures. That code is not in this repo. Do not quote 24.9 as a result. The rerun in this repo gives 23.5. Report the rerun numbers.
4. The proposal's success criteria were that the HSMM would fit held-out engines better than the HMM, that its RMSE would beat the HMM on every subset, and that 90 percent intervals would cover about 90 percent. These did not fully hold. The report should say so directly.
5. The HSMM duration family is restricted. This is a fair point for the discussion on why the HSMM barely beat the HMM.
6. Files not reviewed by the assistant in the latest chat were src/common.py, src/predict.py, the branching model file, src/metrics.py, and the run scripts. The math in the report must match the code, so these need to be read before the model section is final.
7. How the RUL point estimate and interval are computed (median or mean, which percentiles, and how the cap of 125 is applied) needs to be confirmed from src/predict.py and stated in the report.
8. The stage count comparison was only run on FD001, and all runs use K = 5. Say this in the report.

## 9. Remaining work

Suggested split, to be agreed by the team.

Code and checks.

- Check the HSMM objective plots, especially FD004, and run scripts/synthetic_check.py.
- Optional script that collects the 12 result JSON files into one summary table and one side-by-side figure of the objective curves.
- Optional, review src/common.py, src/predict.py, and the branching file against the report math.

Report (PDF, 4 to 6 pages, NeurIPS preprint style).

1. Introduction and problem, related work (the three references above plus any extra), and a figure showing the model structure (stage chain, emissions, and the branching variant).
2. Model section with the math for the HMM, HSMM, and branching model, and the EM steps. A draft for the HMM and HSMM sections was already written to match hmm.py and hsmm.py, and should be asked for again or rewritten from the code.
3. Experiments with the tables in section 7, the objective curves, example stage posteriors, learned durations, and example RUL predictions.
4. Discussion that covers the honest findings in section 7 and the risks in section 8, and a short comparison to the supervised deep learning benchmark in the proposal. Do not claim to beat it unless a published number is looked up and cited.

Gradescope form.

- Team members and a truthful contribution statement for each person.
- Implementation details. Python, our own EM implementation, scikit-learn only for k-means and data handling. No outside model code was reused. State that an AI assistant helped write and debug the code, and follow the course policy on that.
- A link to the repo. Add the instructor and TA as collaborators on GitHub, or make the repo public. Do this before submitting.

Final steps.

- Run `bash scripts/sync.sh "message"` after any change.
- Submit both Gradescope assignments before Fri Dec 11 at 11:59pm. Only one person submits each, and the group must include all three members.
