import numpy as np
from scipy.special import logsumexp

from src.common import (
    gaussian_log_pdf,
    labels_by_proportion,
    labels_by_kmeans,
    emissions_from_labels,
    update_emissions,
    occupancy_stats,
    add_stats,
    relative_change,
)


class LeftToRightHMM:
    def __init__(self, n_stages=5, var_floor=1e-3, seed=0):
        self.K = n_stages
        self.var_floor = var_floor
        self.seed = seed

    def init_params(self, sequences, labels=None):
        if labels is None:
            labels = labels_by_proportion(sequences, np.full(self.K, 1.0 / self.K))
        self.mean, self.var, counts = emissions_from_labels(sequences, labels, self.K, self.var_floor)
        self.stay = np.clip(1.0 - len(sequences) / np.maximum(counts, 1.0), 0.05, 0.999)

    def candidate_labels(self, sequences, n_restarts):
        rng = np.random.default_rng(self.seed)
        candidates = [
            labels_by_proportion(sequences, np.full(self.K, 1.0 / self.K)),
            labels_by_kmeans(sequences, self.K, self.seed),
        ]
        for _ in range(max(n_restarts - 2, 0)):
            candidates.append(labels_by_proportion(sequences, rng.dirichlet(np.full(self.K, 8.0))))
        return candidates

    def choose_init(self, sequences, n_restarts, warmup):
        best = None
        for labels in self.candidate_labels(sequences, n_restarts):
            self.init_params(sequences, labels)
            for _ in range(warmup):
                stats, _ = self.e_step(sequences)
                self.m_step(stats)
            _, ll = self.e_step(sequences)
            if best is None or ll > best[0]:
                best = (ll, self.mean.copy(), self.var.copy(), self.stay.copy())
        _, self.mean, self.var, self.stay = best

    def forward(self, log_b):
        T = len(log_b)
        log_stay = np.log(self.stay)
        log_move = np.log1p(-self.stay)
        log_alpha = np.full((T, self.K), -np.inf)
        log_alpha[0, 0] = log_b[0, 0]
        for t in range(1, T):
            stay_term = log_alpha[t - 1] + log_stay
            move_term = np.full(self.K, -np.inf)
            move_term[1:] = log_alpha[t - 1, :-1] + log_move[:-1]
            log_alpha[t] = np.logaddexp(stay_term, move_term) + log_b[t]
        return log_alpha

    def backward(self, log_b, final_stage):
        T = len(log_b)
        log_stay = np.log(self.stay)
        log_move = np.log1p(-self.stay)
        log_beta = np.full((T, self.K), -np.inf)
        if final_stage:
            log_beta[T - 1, self.K - 1] = log_move[self.K - 1]
        else:
            log_beta[T - 1] = 0.0
        for t in range(T - 2, -1, -1):
            nxt = log_beta[t + 1] + log_b[t + 1]
            stay_term = log_stay + nxt
            move_term = np.full(self.K, -np.inf)
            move_term[:-1] = log_move[:-1] + nxt[1:]
            log_beta[t] = np.logaddexp(stay_term, move_term)
        return log_beta

    def sequence_stats(self, x, final_stage=True):
        T = len(x)
        log_b = gaussian_log_pdf(x, self.mean, self.var)
        log_alpha = self.forward(log_b)
        log_beta = self.backward(log_b, final_stage)
        if final_stage:
            log_lik = log_alpha[T - 1, self.K - 1] + np.log1p(-self.stay[self.K - 1])
        else:
            log_lik = logsumexp(log_alpha[T - 1])
        gamma = np.exp(log_alpha + log_beta - log_lik)
        nxt = log_beta[1:] + log_b[1:]
        stay_count = np.exp(log_alpha[:-1] + np.log(self.stay) + nxt - log_lik).sum(axis=0)
        move_count = np.zeros(self.K)
        move_count[:-1] = np.exp(
            log_alpha[:-1, :-1] + np.log1p(-self.stay[:-1]) + nxt[:, 1:] - log_lik
        ).sum(axis=0)
        if final_stage:
            move_count[-1] = 1.0
        stats = occupancy_stats(gamma.T, x)
        stats["stay"] = stay_count
        stats["move"] = move_count
        return stats, log_lik, gamma

    def m_step(self, stats):
        self.mean, self.var = update_emissions(stats, self.var_floor)
        total = stats["stay"] + stats["move"] + 1e-10
        self.stay = np.clip(stats["stay"] / total, 1e-6, 1 - 1e-6)

    def e_step(self, sequences, weights=None):
        total = None
        total_ll = 0.0
        for i, x in enumerate(sequences):
            w = 1.0 if weights is None else weights[i]
            stats, ll, _ = self.sequence_stats(x)
            total = add_stats(total, stats, w)
            total_ll += ll
        return total, total_ll

    def fit(self, sequences, n_iter=60, tol=1e-8, weights=None, init=True, n_restarts=8, warmup=10):
        if init:
            self.choose_init(sequences, n_restarts, warmup)
        self.history = []
        for it in range(n_iter):
            stats, ll = self.e_step(sequences, weights)
            self.history.append(ll)
            self.m_step(stats)
            if it > 0 and relative_change(ll, self.history[-2]) < tol:
                break
        return self

    def log_likelihood(self, sequences, final_stage=True):
        return float(sum(self.sequence_stats(x, final_stage)[1] for x in sequences))

    def stage_posterior(self, x):
        return self.sequence_stats(x, True)[2]

    def filtered_posterior(self, x):
        log_b = gaussian_log_pdf(x, self.mean, self.var)
        log_alpha = self.forward(log_b)
        log_norm = logsumexp(log_alpha, axis=1, keepdims=True)
        return np.exp(log_alpha - log_norm), float(logsumexp(log_alpha[-1]))

    def sample_rul(self, x, n, rng):
        filtered, _ = self.filtered_posterior(x)
        p = filtered[-1] / filtered[-1].sum()
        stages = rng.choice(self.K, size=n, p=p)
        rul = rng.geometric(1.0 - self.stay[stages]) - 1
        for j in range(1, self.K):
            mask = stages < j
            rul[mask] += rng.geometric(1.0 - self.stay[j], size=mask.sum())
        return rul

    def sample(self, rng):
        stage = 0
        xs = []
        stages = []
        while True:
            xs.append(rng.normal(self.mean[stage], np.sqrt(self.var[stage])))
            stages.append(stage)
            if rng.random() < self.stay[stage]:
                continue
            if stage == self.K - 1:
                break
            stage += 1
        return np.array(xs), np.array(stages)
