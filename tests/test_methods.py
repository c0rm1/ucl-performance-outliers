import numpy as np

from ucl.methods import cure, kmeans, knn_distance, lof, mahalanobis, pam, rock, silhouette


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    return np.r_[rng.normal(0, .3, (30, 2)), rng.normal(5, .3, (30, 2))], np.r_[np.zeros(30), np.ones(30)]


def test_kmeans_and_pam_recover_blobs():
    X, y = blobs()
    lab, C, sse, log = kmeans(X, 2)
    assert len(set(zip(lab, y))) == 2 and all(a >= b - 1e-9 for a, b in zip(log, log[1:]))   # SSE never rises
    pl, med, cost = pam(X, 2)
    assert len(set(zip(pl, y))) == 2 and silhouette(X, lab) > .8


def test_cure_and_rock():
    X, y = blobs(1)
    assert len(set(zip(cure(X, 2), y))) == 2
    T = np.r_[np.tile([1, 1, 0, 0], (10, 1)), np.tile([0, 0, 1, 1], (10, 1))]
    assert len(set(rock(T, 2, theta=.5)[:10])) == 1 and len(set(rock(T, 2, theta=.5))) == 2


def test_outlier_scores_find_the_planted_point():
    X, _ = blobs(2); X = np.r_[X, [[2.5, 12]]]
    for s in (mahalanobis(X), knn_distance(X, 5), lof(X, 10)):
        assert s.argmax() == len(X) - 1
