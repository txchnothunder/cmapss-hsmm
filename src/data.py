import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

SENSORS_14 = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]

MULTI_CONDITION = {"FD002", "FD004"}


def load_subset(subset, data_dir="data"):
    train = pd.read_csv(f"{data_dir}/train_{subset}.txt", sep=r"\s+", header=None, names=COLUMNS)
    test = pd.read_csv(f"{data_dir}/test_{subset}.txt", sep=r"\s+", header=None, names=COLUMNS)
    rul = np.loadtxt(f"{data_dir}/RUL_{subset}.txt")
    return train, test, rul


def add_train_rul(train):
    max_cycle = train.groupby("unit")["cycle"].transform("max")
    train = train.copy()
    train["rul"] = max_cycle - train["cycle"]
    return train


def normalize(train, test, sensors=SENSORS_14, by_condition=False, n_conditions=6, seed=0):
    train = train.copy()
    test = test.copy()
    train[sensors] = train[sensors].astype(float)
    test[sensors] = test[sensors].astype(float)
    if not by_condition:
        mean = train[sensors].mean()
        std = train[sensors].std().replace(0, 1)
        train[sensors] = (train[sensors] - mean) / std
        test[sensors] = (test[sensors] - mean) / std
        return train, test
    ops = ["op1", "op2", "op3"]
    scale = train[ops].std().replace(0, 1)
    km = KMeans(n_conditions, n_init=10, random_state=seed).fit(train[ops] / scale)
    train["condition"] = km.predict(train[ops] / scale)
    test["condition"] = km.predict(test[ops] / scale)
    for c in range(n_conditions):
        rows = train["condition"] == c
        mean = train.loc[rows, sensors].mean()
        std = train.loc[rows, sensors].std().replace(0, 1)
        train.loc[rows, sensors] = (train.loc[rows, sensors] - mean) / std
        test_rows = test["condition"] == c
        test.loc[test_rows, sensors] = (test.loc[test_rows, sensors] - mean) / std
    return train, test


def to_sequences(df, sensors=SENSORS_14):
    return [g[sensors].to_numpy() for _, g in df.groupby("unit")]


def split_engines(sequences, val_fraction=0.2, seed=0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sequences))
    n_val = int(len(sequences) * val_fraction)
    val = [sequences[i] for i in order[:n_val]]
    train = [sequences[i] for i in order[n_val:]]
    return train, val
