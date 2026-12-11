import numpy as np
from scipy.special import logsumexp

from src.hmm import LeftToRightHMM
from src.common import (
    gaussian_log_pdf,
    update_emissions,
    occupancy_stats,
    add_stats,
    relative_change,
)


def log_duration_table(mean, std, max_duration):
    d = np.arange(1, max_duration + 1)[None, :]
    log_p = -0.5 * ((d - mean[:, None]) / std[:, None]) ** 2
    return log_p - logsumexp(log_p, axis=1, keepdims=True)


def fit_duration_row(counts, d, min_std, n_newton=30):
    n = counts.sum() + 1e-10
    mean = (counts * d).sum() / n
    std = max(np.sqrt((counts * (d - mean) ** 2).sum() / n), min_std)
    z = (d - mean) / std
    features = np.stack([z, z ** 2])
    target = (features * counts).sum(axis=1) / n
    eta = np.array([0.0, -0.5])

    def objective(e):
        return e @ target - logsumexp(e @ features)

    for _ in range(n_newton):
        s = eta @ features
        p = np.exp(s - logsumexp(s))
        mu = features @ p
        grad = target - mu
        if np.abs(grad).max() < 1e-10:
            break
        cov = (features * p) @ features.T - np.outer(mu, mu)
        step = np.linalg.solve(cov + 1e-9 * np.eye(2), grad)
        scale = 1.0
        current = objective(eta)
        while scale > 1e-8 and objective(eta + scale * step) < current:
            scale *= 0.5
        eta = eta + scale * step
    s = eta @ features
    return s - logsumexp(s)


class LeftToRightHSMM:
    def __init__(self, n_stages=5, max_duration=None, var_floor=1e-3, min_std=1.0, seed=0):
        self.K = n_stages
        self.D = max_duration
        self.var_floor = var_floor
        self.min_std = min_std
        self.seed = seed

    def init_params(self, sequences, hmm_iters=30):
        hmm = LeftToRightHMM(self.K, self.var_floor, self.seed).fit(sequences, n_iter=hmm_iters)
        self.mean, self.var = hmm.mean.copy(), hmm.var.copy()
        if self.D is None:
            self.D = int(max(len(x) for x in sequences))
        d = np.arange(1, self.D + 1)[None, :]
        log_p = np.log1p(-hmm.stay)[:, None] + (d - 1) * np.log(hmm.stay)[:, None]
        self.log_dur = log_p - logsumexp(log_p, axis=1, keepdims=True)
        self.update_duration_moments()

    def set_durations(self):
        self.log_dur = log_duration_table(self.dur_mean, self.dur_std, self.D)
        self.update_duration_moments()

    def update_duration_moments(self):
        d = np.arange(1, self.D + 1)[None, :]
        p = np.exp(self.log_dur)
        self.dur_mean = (p * d).sum(axis=1)
        self.dur_std = np.sqrt(np.maximum((p * d ** 2).sum(axis=1) - self.dur_mean ** 2, 0.0))

    def segment_scores(self, cum, k, T, D):
        ends = np.arange(1, T + 1)[:, None]
        lengths = np.arange(1, D + 1)[None, :]
        prev = ends - lengths
        valid = prev >= 0
        prev_clip = np.maximum(prev, 0)
        seg = cum[1:, k][:, None] - cum[prev_clip, k] + self.log_dur[k, :D][None, :]
        seg[~valid] = -np.inf
        return seg, prev_clip, valid

    def forward(self, log_b):
        T = len(log_b)
        D = min(self.D, T)
        cum = np.vstack([np.zeros(self.K), np.cumsum(log_b, axis=0)])
        alpha = np.full((self.K, T + 1), -np.inf)
        start = np.full(T + 1, -np.inf)
        start[0] = 0.0
        segs = []
        previous = start
        for k in range(self.K):
            seg, prev_clip, valid = self.segment_scores(cum, k, T, D)
            alpha[k, 1:] = logsumexp(previous[prev_clip] + seg, axis=1)
            segs.append((seg, prev_clip, valid))
            previous = alpha[k]
        return alpha, start, cum, segs

    def backward(self, T, D, segs):
        beta = np.full((self.K, T + 1), -np.inf)
        beta[self.K - 1, T] = 0.0
        starts = np.arange(0, T)[:, None]
        lengths = np.arange(1, D + 1)[None, :]
        ends = starts + lengths
        ok = ends <= T
        ends_clip = np.minimum(ends, T)
        cols = np.broadcast_to(np.arange(D)[None, :], ends.shape)
        for k in range(self.K - 2, -1, -1):
            seg_next = segs[k + 1][0]
            vals = seg_next[ends_clip - 1, cols] + beta[k + 1][ends_clip]
            vals[~ok] = -np.inf
            beta[k, :T] = logsumexp(vals, axis=1)
        return beta

    def sequence_stats(self, x):
        T = len(x)
        D = min(self.D, T)
        log_b = gaussian_log_pdf(x, self.mean, self.var)
        alpha, start, cum, segs = self.forward(log_b)
        beta = self.backward(T, D, segs)
        log_lik = alpha[self.K - 1, T]
        dur_counts = np.zeros((self.K, self.D))
        gamma = np.zeros((self.K, T))
        previous = start
        for k in range(self.K):
            seg, prev_clip, valid = segs[k]
            log_post = previous[prev_clip] + seg + beta[k, 1:][:, None] - log_lik
            post = np.exp(log_post)
            post[~valid] = 0.0
            dur_counts[k, :D] = post.sum(axis=0)
            ends = np.broadcast_to(np.arange(1, T + 1)[:, None], post.shape)
            starts_w = np.bincount(prev_clip[valid], weights=post[valid], minlength=T + 1)
            ends_w = np.bincount(ends[valid], weights=post[valid], minlength=T + 1)
            gamma[k] = np.cumsum(starts_w - ends_w)[:T]
            previous = alpha[k]
        stats = occupancy_stats(gamma, x)
        stats["dur_counts"] = dur_counts
        return stats, log_lik, gamma

    def m_step(self, stats):
        self.mean, self.var = update_emissions(stats, self.var_floor)
        counts = stats["dur_counts"]
        d = np.arange(1, self.D + 1).astype(float)
        self.log_dur = np.array([fit_duration_row(counts[k], d, self.min_std) for k in range(self.K)])
        self.update_duration_moments()

    def e_step(self, sequences, weights=None):
        total = None
        total_ll = 0.0
        for i, x in enumerate(sequences):
            w = 1.0 if weights is None else weights[i]
            stats, ll, _ = self.sequence_stats(x)
            total = add_stats(total, stats, w)
            total_ll += ll
        return total, total_ll

    def fit(self, sequences, n_iter=40, tol=1e-8, weights=None, init=True):
        if init:
            self.init_params(sequences)
        self.history = []
        for it in range(n_iter):
            stats, ll = self.e_step(sequences, weights)
            self.history.append(ll)
            self.m_step(stats)
            if it > 0 and relative_change(ll, self.history[-2]) < tol:
                break
        return self

    def log_likelihood(self, sequences):
        total = 0.0
        for x in sequences:
            log_b = gaussian_log_pdf(x, self.mean, self.var)
            alpha, _, _, _ = self.forward(log_b)
            total += alpha[self.K - 1, len(x)]
        return float(total)

    def stage_posterior(self, x):
        return self.sequence_stats(x)[2].T

    def log_survival(self):
        return np.logaddexp.accumulate(self.log_dur[:, ::-1], axis=1)[:, ::-1]

    def current_state_posterior(self, x):
        T = len(x)
        D = min(self.D, T)
        log_b = gaussian_log_pdf(x, self.mean, self.var)
        alpha, start, cum, _ = self.forward(log_b)
        log_surv = self.log_survival()
        scores = np.full((self.K, D), -np.inf)
        previous = start
        for k in range(self.K):
            u = np.arange(1, D + 1)
            began = T - u
            scores[k] = previous[began] + cum[T, k] - cum[began, k] + log_surv[k, :D]
            previous = alpha[k]
        scores -= logsumexp(scores)
        return np.exp(scores)

    def sample_rul(self, x, n, rng):
        post = self.current_state_posterior(x)
        flat = rng.choice(post.size, size=n, p=post.ravel() / post.sum())
        stages, elapsed = np.divmod(flat, post.shape[1])
        elapsed = elapsed + 1
        rul = np.zeros(n, dtype=int)
        for k in range(self.K):
            for u in np.unique(elapsed[stages == k]):
                idx = np.where((stages == k) & (elapsed == u))[0]
                tail = self.log_dur[k, u - 1:]
                p = np.exp(tail - logsumexp(tail))
                rul[idx] = rng.choice(len(tail), size=len(idx), p=p)
        for j in range(1, self.K):
            mask = stages < j
            p = np.exp(self.log_dur[j])
            rul[mask] += rng.choice(self.D, size=mask.sum(), p=p) + 1
        return rul

    def sample(self, rng):
        xs = []
        stages = []
        for k in range(self.K):
            d = rng.choice(self.D, p=np.exp(self.log_dur[k])) + 1
            xs.append(rng.normal(self.mean[k], np.sqrt(self.var[k]), size=(d, self.mean.shape[1])))
            stages.extend([k] * d)
        return np.vstack(xs), np.array(stages)
