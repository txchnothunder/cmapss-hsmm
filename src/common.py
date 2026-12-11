import numpy as np
from sklearn.cluster import KMeans


def gaussian_log_pdf(x, mean, var):
    diff = x[:, None, :] - mean[None, :, :]
    return -0.5 * np.sum(np.log(2 * np.pi * var)[None] + diff ** 2 / var[None], axis=2)


def labels_by_proportion(sequences, proportions):
    edges = np.cumsum(proportions)[:-1]
    return [np.searchsorted(edges, (np.arange(len(x)) + 0.5) / len(x), side="right") for x in sequences]


def labels_by_kmeans(sequences, n_stages, seed=0):
    frames = np.vstack(sequences)
    times = np.concatenate([(np.arange(len(x)) + 0.5) / len(x) for x in sequences])
    km = KMeans(n_stages, n_init=3, random_state=seed).fit(frames)
    order = np.argsort([times[km.labels_ == c].mean() for c in range(n_stages)])
    rank = np.empty(n_stages, dtype=int)
    rank[order] = np.arange(n_stages)
    labels = rank[km.labels_]
    return np.split(labels, np.cumsum([len(x) for x in sequences])[:-1])


def emissions_from_labels(sequences, labels, n_stages, var_floor):
    frames = np.vstack(sequences)
    all_labels = np.concatenate(labels)
    d = frames.shape[1]
    mean = np.zeros((n_stages, d))
    var = np.ones((n_stages, d))
    counts = np.zeros(n_stages)
    for k in range(n_stages):
        chunk = frames[all_labels == k]
        counts[k] = len(chunk)
        if len(chunk) > 1:
            mean[k] = chunk.mean(axis=0)
            var[k] = np.maximum(chunk.var(axis=0), var_floor)
        else:
            mean[k] = frames.mean(axis=0)
            var[k] = np.maximum(frames.var(axis=0), var_floor)
    return mean, var, counts


def update_emissions(stats, var_floor):
    n = stats["occupancy"][:, None] + 1e-10
    mean = stats["sum_x"] / n
    var = np.maximum(stats["sum_xx"] / n - mean ** 2, var_floor)
    return mean, var


def occupancy_stats(gamma, x):
    return {
        "occupancy": gamma.sum(axis=1),
        "sum_x": gamma @ x,
        "sum_xx": gamma @ (x ** 2),
    }


def add_stats(total, new, weight=1.0):
    if total is None:
        return {key: weight * value for key, value in new.items()}
    for key, value in new.items():
        total[key] = total[key] + weight * value
    return total


def relative_change(new, old):
    return abs(new - old) / (abs(old) + 1e-12)
