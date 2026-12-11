import json
import os
import sys

sys.path.insert(0, ".")

import numpy as np

from src.hmm import LeftToRightHMM
from src.hsmm import LeftToRightHSMM
from src.plots import plot_objective

MEAN = np.array([[0.0, 0.0, 0.0], [1.5, -1.0, 0.5], [3.0, 1.0, 1.0], [5.0, 3.0, 2.0]])


def true_hmm():
    m = LeftToRightHMM(n_stages=4)
    m.mean = MEAN.copy()
    m.var = np.full((4, 3), 0.5)
    m.stay = np.array([0.97, 0.96, 0.95, 0.93])
    return m


def true_hsmm():
    m = LeftToRightHSMM(n_stages=4, max_duration=150)
    m.mean = MEAN.copy()
    m.var = np.full((4, 3), 0.5)
    m.dur_mean = np.array([60.0, 40.0, 30.0, 15.0])
    m.dur_std = np.array([6.0, 5.0, 4.0, 3.0])
    m.set_durations()
    return m


def coverage_and_rmse(model, truth, rng, n_engines=60):
    errors = []
    covered = []
    for _ in range(n_engines):
        x = truth.sample(rng)[0]
        remaining = int(rng.integers(5, 40))
        if len(x) <= remaining + 5:
            continue
        samples = model.sample_rul(x[: len(x) - remaining], 500, rng)
        errors.append(samples.mean() - remaining)
        lo, hi = np.percentile(samples, [5, 95])
        covered.append(lo <= remaining <= hi)
    return float(np.sqrt(np.mean(np.square(errors)))), float(np.mean(covered))


def main():
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(0)
    out = {}
    histories = {}
    for name, truth, cls in (("hmm", true_hmm(), LeftToRightHMM), ("hsmm", true_hsmm(), LeftToRightHSMM)):
        data = [truth.sample(rng)[0] for _ in range(100)]
        model = cls(n_stages=4).fit(data, n_iter=60)
        h = np.array(model.history)
        rmse_value, coverage = coverage_and_rmse(model, truth, rng)
        entry = {
            "log_likelihood_never_decreases": bool(np.all(np.diff(h) > -1e-6)),
            "max_emission_mean_error": float(np.abs(model.mean - truth.mean).max()),
            "rul_rmse": rmse_value,
            "interval_coverage_90": coverage,
        }
        if name == "hmm":
            entry["true_stay"] = truth.stay.tolist()
            entry["learned_stay"] = model.stay.round(4).tolist()
        else:
            entry["true_duration_mean"] = truth.dur_mean.tolist()
            entry["learned_duration_mean"] = model.dur_mean.round(2).tolist()
            entry["true_duration_std"] = truth.dur_std.tolist()
            entry["learned_duration_std"] = model.dur_std.round(2).tolist()
        out[name] = entry
        histories[name] = model.history

    with open("results/synthetic_check.json", "w") as f:
        json.dump(out, f, indent=2)
    plot_objective(histories, "results/synthetic_objective.png")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
