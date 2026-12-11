import numpy as np
from sklearn.mixture import GaussianMixture


class GMMBaseline:
    def __init__(self, n_components=5, seed=0):
        self.gmm = GaussianMixture(n_components, covariance_type="diag", random_state=seed)

    def fit(self, sequences):
        self.gmm.fit(np.vstack(sequences))
        return self

    def log_likelihood(self, sequences):
        return float(sum(self.gmm.score_samples(x).sum() for x in sequences))
