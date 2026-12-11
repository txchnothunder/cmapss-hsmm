import argparse
import json
import os
import sys

sys.path.insert(0, ".")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_subset, normalize, to_sequences, SENSORS_14, MULTI_CONDITION
from src.hmm import LeftToRightHMM
from src.hsmm import LeftToRightHSMM
from src.branching import BranchingHMM
from src.plots import BLUE, ORANGE, style


def load_sequences(subset, data_dir):
    train, test, _ = load_subset(subset, data_dir)
    train, test = normalize(train, test, by_condition=subset in MULTI_CONDITION)
    return to_sequences(train)


def duration_figure(hmm, hsmm, path):
    K = hsmm.K
    d = np.arange(1, hsmm.D + 1)
    fig, axes = plt.subplots(1, K, figsize=(7.0, 1.9), sharey=True)
    for k in range(K):
        ax = axes[k]
        geometric = (1 - hmm.stay[k]) * hmm.stay[k] ** (d - 1)
        ax.plot(d, geometric, color=ORANGE, linewidth=1.5, label="HMM (implied)")
        ax.plot(d, np.exp(hsmm.log_dur[k]), color=BLUE, linewidth=1.5, label="HSMM (learned)")
        upper = hsmm.dur_mean[k] + 4 * hsmm.dur_std[k]
        ax.set_xlim(0, max(upper, 3.0 / (1 - hmm.stay[k])))
        ax.set_title(f"stage {k + 1}", fontsize=8)
        ax.set_xlabel("cycles in stage", fontsize=8)
        style(ax)
    axes[0].set_ylabel("probability", fontsize=8)
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def branch_figure(model, weights, path):
    means = [comp.mean.T for comp in model.components]
    limit = max(np.abs(m).max() for m in means)
    fig, axes = plt.subplots(1, len(means), figsize=(7.0, 3.0), sharey=True)
    for c, ax in enumerate(np.atleast_1d(axes)):
        image = ax.imshow(means[c], aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_xticks(range(model.K))
        ax.set_xticklabels([str(k + 1) for k in range(model.K)], fontsize=7)
        ax.set_xlabel("stage", fontsize=8)
        ax.set_title(f"Branch {c + 1} ({100 * weights[c]:.0f}% of engines)", fontsize=8)
        ax.set_yticks(range(len(SENSORS_14)))
        ax.set_yticklabels(SENSORS_14, fontsize=7)
    fig.colorbar(image, ax=axes, shrink=0.8, label="mean (z-score)")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--duration-subset", default="FD001")
    parser.add_argument("--branch-subset", default="FD003")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    seqs = load_sequences(args.duration_subset, args.data_dir)
    hmm = LeftToRightHMM(5).fit(seqs, n_iter=60)
    hsmm = LeftToRightHSMM(5).fit(seqs, n_iter=40)
    duration_figure(hmm, hsmm, f"{args.out_dir}/{args.duration_subset}_durations.png")

    hmm_mean = 1.0 / (1.0 - hmm.stay)
    hmm_std = np.sqrt(hmm.stay) / (1.0 - hmm.stay)

    seqs = load_sequences(args.branch_subset, args.data_dir)
    branching = BranchingHMM(5, 2).fit(seqs, n_iter=60)
    weights = np.exp(branching.log_pi)
    order = np.argsort(-weights)
    branching.components = [branching.components[i] for i in order]
    weights = weights[order]
    branch_figure(branching, weights, f"{args.out_dir}/{args.branch_subset}_branch_means.png")

    out = {
        "duration_subset": args.duration_subset,
        "hmm_stage_mean_cycles": hmm_mean.round(2).tolist(),
        "hmm_stage_std_cycles": hmm_std.round(2).tolist(),
        "hsmm_stage_mean_cycles": hsmm.dur_mean.round(2).tolist(),
        "hsmm_stage_std_cycles": hsmm.dur_std.round(2).tolist(),
        "branch_subset": args.branch_subset,
        "branch_weights": weights.round(4).tolist(),
        "branch_stage_mean_cycles": [(1.0 / (1.0 - c.stay)).round(2).tolist() for c in branching.components],
    }
    with open(f"{args.out_dir}/learned_structure.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
