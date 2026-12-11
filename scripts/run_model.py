import argparse
import json
import os
import sys

sys.path.insert(0, ".")

import numpy as np

from src.data import load_subset, normalize, to_sequences, MULTI_CONDITION
from src.hmm import LeftToRightHMM
from src.hsmm import LeftToRightHSMM
from src.branching import BranchingHMM
from src.baseline import GMMBaseline
from src.predict import predict_all
from src.metrics import rmse, phm_score, interval_coverage
from src import plots


def build_model(name, stages, args):
    if name == "hmm":
        return LeftToRightHMM(n_stages=stages)
    if name == "hsmm":
        return LeftToRightHSMM(n_stages=stages)
    return BranchingHMM(n_stages=stages, n_branches=args.branches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--model", choices=["hmm", "hsmm", "branching"], default="hmm")
    parser.add_argument("--stages", type=int, default=5)
    parser.add_argument("--branches", type=int, default=2)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--cap", type=int, default=125)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"{args.subset}_{args.model}_K{args.stages}"

    train, test, true_rul = load_subset(args.subset, args.data_dir)
    train, test = normalize(train, test, by_condition=args.subset in MULTI_CONDITION)
    train_seqs = to_sequences(train)
    test_seqs = to_sequences(test)

    model = build_model(args.model, args.stages, args)
    model.fit(train_seqs, n_iter=args.iters)

    cap = args.cap if args.cap > 0 else None
    pred = predict_all(model, test_seqs, cap=cap)
    naive = np.full(len(true_rul), true_rul.mean())

    result = {
        "subset": args.subset,
        "model": args.model,
        "stages": args.stages,
        "rul_cap_on_predictions": cap,
        "train_log_likelihood": model.history[-1],
        "iterations": len(model.history),
        "rmse": rmse(pred["mean"], true_rul),
        "rmse_naive_mean": rmse(naive, true_rul),
        "phm_score": phm_score(pred["mean"], true_rul),
        "interval_coverage_90": interval_coverage(pred["lower"], pred["upper"], true_rul),
        "objective_history": [float(v) for v in model.history],
    }
    with open(f"{args.out_dir}/{tag}.json", "w") as f:
        json.dump(result, f, indent=2)

    plots.plot_objective({args.model: model.history}, f"{args.out_dir}/{tag}_objective.png")
    plots.plot_stage_posterior(model.stage_posterior(train_seqs[0]), f"{args.out_dir}/{tag}_stages.png", "Engine 1")
    plots.plot_rul(true_rul, pred["mean"], pred["lower"], pred["upper"], f"{args.out_dir}/{tag}_rul.png",
                   f"{args.subset} {args.model} (RMSE {result['rmse']:.1f})")

    print(json.dumps({k: v for k, v in result.items() if k != "objective_history"}, indent=2))


if __name__ == "__main__":
    main()
