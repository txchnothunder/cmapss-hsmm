import argparse
import json
import os
import sys

sys.path.insert(0, ".")

from src.data import load_subset, normalize, to_sequences, split_engines, MULTI_CONDITION
from src.hmm import LeftToRightHMM
from src.hsmm import LeftToRightHSMM
from src.branching import BranchingHMM
from src.baseline import GMMBaseline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--stages", type=int, nargs="+", default=[3, 4, 5, 6, 7])
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    train, test, _ = load_subset(args.subset, args.data_dir)
    train, test = normalize(train, test, by_condition=args.subset in MULTI_CONDITION)
    fit_seqs, val_seqs = split_engines(to_sequences(train), 0.2, seed=0)
    n_val_cycles = sum(len(x) for x in val_seqs)

    rows = []
    for K in args.stages:
        models = {
            "gmm": GMMBaseline(K).fit(fit_seqs),
            "hmm": LeftToRightHMM(K).fit(fit_seqs, n_iter=args.iters),
            "hsmm": LeftToRightHSMM(K).fit(fit_seqs, n_iter=args.iters),
            "branching": BranchingHMM(K, 2).fit(fit_seqs, n_iter=args.iters),
        }
        row = {"stages": K}
        for name, model in models.items():
            row[name] = model.log_likelihood(val_seqs) / n_val_cycles
        rows.append(row)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

    with open(f"{args.out_dir}/{args.subset}_model_comparison.json", "w") as f:
        json.dump({"metric": "validation log-likelihood per cycle", "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
