"""Clustering and outlier detection, written out by hand where the exam asks for it.

k-means (Lloyd), PAM (k-medoids, swap), CURE (representative points), ROCK (links on categorical tags),
plus outlier scores: z-score, IQR fences, Mahalanobis distance, k-NN distance and LOF.
BIRCH (CF-tree) and DBSCAN come from scikit-learn.
"""
from __future__ import annotations

import itertools

import numpy as np


def standardise(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-9)


def d2(A, B):
    return ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)


# ---------------------------------------------------------------- partitioning
def kmeans(X, k, seed=0, iters=100, init=None):
    """Lloyd's algorithm with k-means++ seeding. Returns labels, centroids, SSE and the iteration log."""
    rng = np.random.default_rng(seed)
    if init is None:
        C = [X[rng.integers(len(X))]]
        for _ in range(k - 1):
            p = d2(X, np.array(C)).min(1); C.append(X[rng.choice(len(X), p=p / p.sum())])
        C = np.array(C)
    else:
        C = np.array(init, float)
    log = []
    for it in range(iters):
        lab = d2(X, C).argmin(1)
        newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        sse = float(((X - newC[lab]) ** 2).sum()); log.append(sse)
        if np.allclose(newC, C):
            break
        C = newC
    return lab, C, sse, log


def pam(X, k, seed=0):
    """Partitioning Around Medoids: BUILD greedily, then SWAP while total distance falls."""
    D = np.sqrt(d2(X, X)); n = len(X)
    med = [int(D.sum(1).argmin())]
    while len(med) < k:
        cur = D[:, med].min(1)
        gains = [(cur - np.minimum(cur, D[:, c])).sum() if c not in med else -1 for c in range(n)]
        med.append(int(np.argmax(gains)))
    cost = D[:, med].min(1).sum(); improved = True
    while improved:
        improved = False
        for i, h in itertools.product(range(k), range(n)):
            if h in med:
                continue
            trial = med.copy(); trial[i] = h
            c = D[:, trial].min(1).sum()
            if c < cost - 1e-9:
                med, cost, improved = trial, c, True
    return D[:, med].argmin(1), med, float(cost)


def silhouette(X, lab):
    D = np.sqrt(d2(X, X)); s = []
    for i in range(len(X)):
        same = lab == lab[i]
        if same.sum() <= 1:
            s.append(0.0); continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, lab == c].mean() for c in set(lab) if c != lab[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


# ---------------------------------------------------------------- hierarchical: CURE and ROCK
def cure(X, k, c=4, alpha=0.3):
    """Agglomerative clustering where each cluster keeps c well-scattered points shrunk by alpha towards its mean;
    the distance between clusters is the closest pair of representatives."""
    clusters = [[i] for i in range(len(X))]
    reps = [X[[i]] for i in range(len(X))]

    def representatives(idx):
        P = X[idx]; m = P.mean(0)
        chosen = [P[np.argmax(((P - m) ** 2).sum(1))]]
        while len(chosen) < min(c, len(P)):
            dd = d2(P, np.array(chosen)).min(1); chosen.append(P[np.argmax(dd)])
        R = np.array(chosen)
        return R + alpha * (m - R)

    while len(clusters) > k:
        best, pair = np.inf, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                dist = d2(reps[i], reps[j]).min()
                if dist < best:
                    best, pair = dist, (i, j)
        i, j = pair
        clusters[i] += clusters[j]; del clusters[j]; del reps[j]
        reps[i] = representatives(clusters[i])
    lab = np.empty(len(X), int)
    for c_, idx in enumerate(clusters):
        lab[idx] = c_
    return lab


def rock(T, k, theta=0.5):
    """ROCK on binary tag sets T (n × m booleans): neighbours share Jaccard ≥ θ; link(i, j) = common neighbours;
    merge the pair with the highest goodness = links / ((ni+nj)^(1+2f) − ni^(1+2f) − nj^(1+2f)), f = (1−θ)/(1+θ)."""
    T = T.astype(bool)
    inter = T.astype(int) @ T.T.astype(int); size = T.sum(1)
    jac = inter / np.maximum(1, size[:, None] + size[None, :] - inter)
    A = (jac >= theta).astype(int)
    L = A @ A
    f = (1 - theta) / (1 + theta); e = 1 + 2 * f
    clusters = [[i] for i in range(len(T))]
    while len(clusters) > k:
        best, pair = -1, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                links = L[np.ix_(clusters[i], clusters[j])].sum()
                ni, nj = len(clusters[i]), len(clusters[j])
                g = links / ((ni + nj) ** e - ni ** e - nj ** e)
                if g > best:
                    best, pair = g, (i, j)
        if best <= 0:
            break
        i, j = pair
        clusters[i] += clusters[j]; del clusters[j]
    lab = np.empty(len(T), int)
    for c_, idx in enumerate(clusters):
        lab[idx] = c_
    return lab


# ---------------------------------------------------------------- outlier scores
def z_max(X):
    return np.abs(standardise(X)).max(1)


def iqr_flags(X, k=1.5):
    q1, q3 = np.percentile(X, [25, 75], axis=0); iqr = q3 - q1
    return ((X < q1 - k * iqr) | (X > q3 + k * iqr)).sum(1)


def mahalanobis(X):
    mu = X.mean(0); S = np.cov(X, rowvar=False)
    Si = np.linalg.pinv(S)
    Z = X - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", Z, Si, Z))


def knn_distance(X, k=5):
    D = np.sqrt(d2(X, X)); np.fill_diagonal(D, np.inf)
    return np.sort(D, 1)[:, k - 1]


def lof(X, k=10):
    """Local outlier factor, from the definitions: reach-dist, local reachability density, ratio to neighbours'."""
    D = np.sqrt(d2(X, X)); np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, 1)[:, :k]
    kd = D[np.arange(len(X)), nn[:, -1]]
    reach = np.maximum(D[np.arange(len(X))[:, None], nn], kd[nn])
    lrd = 1 / (reach.mean(1) + 1e-12)
    return lrd[nn].mean(1) / lrd
