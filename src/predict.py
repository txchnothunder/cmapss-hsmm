import numpy as np


def predict_rul(model, x, n_samples=500, seed=0, cap=None):
    rng = np.random.default_rng(seed)
    samples = model.sample_rul(x, n_samples, rng).astype(float)
    if cap is not None:
        samples = np.minimum(samples, cap)
    return {
        "mean": float(samples.mean()),
        "median": float(np.median(samples)),
        "lower": float(np.percentile(samples, 5)),
        "upper": float(np.percentile(samples, 95)),
    }


def predict_all(model, sequences, n_samples=500, seed=0, cap=None):
    results = [predict_rul(model, x, n_samples, seed + i, cap) for i, x in enumerate(sequences)]
    return {key: np.array([r[key] for r in results]) for key in results[0]}
