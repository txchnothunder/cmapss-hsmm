import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans

from src.hmm import LeftToRightHMM
from src.common import relative_change


class BranchingHMM:
    def __init__(self, n_stages=5, n_branches=2, tail=25, seed=0):
        self.K = n_stages
        self.C = n_branches
        self.tail = tail
        self.seed = seed

    def init_params(self, sequences):
        features = np.array([x[-self.tail:].mean(axis=0) for x in sequences])
        labels = KMeans(self.C, n_init=10, random_state=self.seed).fit_predict(features)
        self.components = []
        for c in range(self.C):
            members = [x for x, label in zip(sequences, labels) if label == c]
            comp = LeftToRightHMM(self.K, seed=self.seed)
            comp.fit(members, n_iter=15)
            self.components.append(comp)
        counts = np.bincount(labels, minlength=self.C) + 1.0
        self.log_pi = np.log(counts / counts.sum())

    def responsibilities(self, sequences):
        log_joint = np.array(
            [[self.log_pi[c] + comp.sequence_stats(x)[1] for c, comp in enumerate(self.components)] for x in sequences]
        )
        log_norm = logsumexp(log_joint, axis=1, keepdims=True)
        return np.exp(log_joint - log_norm), float(log_norm.sum())

    def fit(self, sequences, n_iter=60, tol=1e-8):
        self.init_params(sequences)
        self.history = []
        for it in range(n_iter):
            resp, ll = self.responsibilities(sequences)
            self.history.append(ll)
            self.log_pi = np.log(resp.sum(axis=0) / len(sequences) + 1e-12)
            for c, comp in enumerate(self.components):
                stats, _ = comp.e_step(sequences, weights=resp[:, c])
                comp.m_step(stats)
            if it > 0 and relative_change(ll, self.history[-2]) < tol:
                break
        self.resp = resp
        return self

    def log_likelihood(self, sequences):
        return self.responsibilities(sequences)[1]

    def branch_posterior(self, x):
        log_joint = np.array(
            [self.log_pi[c] + comp.filtered_posterior(x)[1] for c, comp in enumerate(self.components)]
        )
        return np.exp(log_joint - logsumexp(log_joint))

    def stage_posterior(self, x):
        post = self.branch_posterior(x)
        c = int(np.argmax(post))
        return self.components[c].stage_posterior(x)

    def sample_rul(self, x, n, rng):
        post = self.branch_posterior(x)
        branches = rng.choice(self.C, size=n, p=post)
        rul = np.zeros(n, dtype=int)
        for c in range(self.C):
            idx = np.where(branches == c)[0]
            if len(idx):
                rul[idx] = self.components[c].sample_rul(x, len(idx), rng)
        return rul
