import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#2a6fbb"
ORANGE = "#d9822b"
GRAY = "#8a8f98"
STAGE_COLORS = ["#cfe3f7", "#9cc3ea", "#5f9bd8", "#2a6fbb", "#12395f", "#0a1f33", "#000000"]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.2, linewidth=0.6)
    ax.tick_params(labelsize=8)


def plot_objective(histories, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    colors = [BLUE, ORANGE, GRAY]
    for i, (name, history) in enumerate(histories.items()):
        ax.plot(np.arange(1, len(history) + 1), history, color=colors[i % 3], linewidth=1.6, label=name)
    ax.set_xlabel("EM iteration", fontsize=9)
    ax.set_ylabel("Training log-likelihood", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_stage_posterior(gamma, path, title=""):
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    K = gamma.shape[1]
    ax.stackplot(
        np.arange(len(gamma)),
        gamma.T,
        colors=STAGE_COLORS[:K],
        labels=[f"stage {k + 1}" for k in range(K)],
        linewidth=0,
    )
    ax.set_xlim(0, len(gamma) - 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Cycle", fontsize=9)
    ax.set_ylabel("P(stage | sensors)", fontsize=9)
    ax.set_title(title, fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=K, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_rul(true, pred, lower, upper, path, title=""):
    order = np.argsort(true)
    idx = np.arange(len(true))
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.fill_between(idx, lower[order], upper[order], color=BLUE, alpha=0.2, linewidth=0, label="90% interval")
    ax.plot(idx, true[order], color="black", linewidth=1.4, label="True RUL")
    ax.scatter(idx, pred[order], s=8, color=BLUE, label="Predicted mean")
    ax.set_xlabel("Test engines, sorted by true RUL", fontsize=9)
    ax.set_ylabel("Remaining useful life (cycles)", fontsize=9)
    ax.set_title(title, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_durations(hsmm, hmm, path):
    K = hsmm.K
    d = np.arange(1, hsmm.D + 1)
    fig, axes = plt.subplots(1, K, figsize=(1.5 * K + 1, 2.2), sharey=True)
    top = 0
    for k in range(K):
        ax = axes[k]
        p_h = np.exp(hsmm.log_dur[k])
        p_g = (1 - hmm.stay[k]) * hmm.stay[k] ** (d - 1)
        ax.plot(d, p_h, color=BLUE, linewidth=1.5, label="HSMM")
        ax.plot(d, p_g, color=ORANGE, linewidth=1.5, label="HMM implied")
        ax.set_title(f"stage {k + 1}", fontsize=8)
        ax.set_xlabel("cycles", fontsize=8)
        top = max(top, p_h.max())
        style(ax)
    axes[0].set_ylabel("P(duration)", fontsize=8)
    axes[0].set_ylim(0, top * 1.3)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_sensor_trajectories(sequences, sensor_index, path, label="sensor"):
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for x in sequences[:40]:
        T = len(x)
        series = np.convolve(x[:, sensor_index], np.ones(5) / 5, mode="valid")
        ax.plot(np.arange(len(series)) - T, series, color=BLUE, alpha=0.35, linewidth=0.7)
    ax.set_xlabel("Cycles relative to failure (0 = failure)", fontsize=9)
    ax.set_ylabel(f"{label} (z-score, 5-cycle avg)", fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
