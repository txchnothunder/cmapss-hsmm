# Learning Engine Health Stages from Sensor Data

Data 275P final project, Fall 2026. Team members are Anthony Ko, Ashley Wong and Ethan Wong.

## What this project does

We use NASA's C-MAPSS dataset of simulated jet engines that run until they fail. Each engine is recorded every flight cycle with 21 sensors and 3 operating settings. We treat each engine as moving through five hidden health stages, and we learn those stages from the sensor readings alone, with no labels.

We wrote our own EM code for three models.

- A left-to-right hidden Markov model (HMM)
- A hidden semi-Markov model (HSMM) that learns how long each stage lasts
- A branching HMM that mixes two degradation paths

For each test engine the code estimates the current stage, then simulates the rest of the engine's life to predict its remaining useful life (RUL) with a 90 percent interval. It reports RMSE, the PHM08 score and interval coverage, and saves plots.

## Setup

You need Python 3. From the project folder, run the following.

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows, use `venv\Scripts\activate` instead of the second line.

## Get the data

The data is not included in this repository. Download the C-MAPSS turbofan engine degradation dataset from NASA's Prognostics Center of Excellence data repository. Put these files in a folder called `data` in the project root, for all four subsets FD001 to FD004.

```
data/train_FD001.txt
data/test_FD001.txt
data/RUL_FD001.txt
```

and the same three files for FD002, FD003 and FD004.

## Run the code

Fit one model on one subset. The model can be hmm, hsmm or branching, and the subset can be FD001, FD002, FD003 or FD004.

```
python scripts/run_model.py --subset FD001 --model hmm
```

This prints the results and saves a JSON file and plots in the `results` folder.

Other scripts.

```
python scripts/compare_models.py --subset FD001 --stages 3 4 5 6 7
python scripts/synthetic_check.py
python scripts/make_report_figures.py
```

The first compares held-out log-likelihood for different numbers of stages. The second tests the EM code on synthetic data with known settings. The third makes the stage duration and branch plots used in the report.

## Folder layout

```
src/        the models (HMM, HSMM, branching HMM), data loading, metrics and plots
scripts/    scripts that run the experiments and make figures
results/    saved results and plots from our runs
data/       the C-MAPSS files, which you add yourself
```

## Reference

A. Saxena, K. Goebel, D. Simon and N. Eklund. Damage propagation modeling for aircraft engine run-to-failure simulation. PHM08, 2008.