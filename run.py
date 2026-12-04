"""Rebuild everything: python run.py   (data/ucl_raw.json.gz from fetch.py)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, Birch
from sklearn.metrics import adjusted_rand_score

from ucl.data import FEATURES, performances
from ucl.methods import cure, iqr_flags, kmeans, knn_distance, lof, mahalanobis, pam, rock, silhouette, standardise, z_max

ROOT = Path(__file__).parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
NAVY, PANEL, ORANGE, BLUE, GREY, INK, GREEN, PURPLE = "#0c1522", "#10223a", "#ff5a1f", "#5aa9ff", "#9aa8bd", "#e8edf5", "#3ecf8e", "#c08cff"
plt.rcParams.update({"font.family": "DejaVu Sans"})


def name_cluster(z):
    """Name a centroid from its biggest standardised features."""
    if z["possession"] > .6 and z["shots"] > .3:
        return "Siege"
    if z["possession"] < -.6 and z["clearances"] > .3:
        return "Low block"
    if z["goals"] + z["conceded"] > 1:
        return "Basketball match"
    if z["possession"] > .3:
        return "Control"
    if z["possession"] < -.3:
        return "Counter"
    return "Even contest"


def main():
    d = performances()
    X = standardise(d[FEATURES].to_numpy(float))
    res = {"performances": len(d), "matches": int(d.match.nunique()), "teams": int(d.team.nunique()),
           "dates": [d.date.min(), d.date.max()]}

    # choose k: SSE elbow and silhouette for k = 2..7
    sweep = {}
    for k in range(2, 8):
        lab, C, sse, _ = kmeans(X, k, seed=0)
        sweep[k] = {"sse": sse, "silhouette": silhouette(X, lab)}
    k = 4
    res["k_sweep"] = sweep
    lab, C, sse, log = kmeans(X, k, seed=0)
    cz = pd.DataFrame(C, columns=FEATURES)
    names = [name_cluster(cz.iloc[j]) for j in range(k)]
    # make names unique
    seen = {}
    for j, n in enumerate(names):
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[j] = f"{n} {seen[n]}"
    d["cluster"] = [names[j] for j in lab]
    res["kmeans"] = {"k": k, "sse": sse, "iterations": len(log), "sse_log": log,
                     "clusters": {names[j]: {"n": int((lab == j).sum()),
                                             "centroid_z": {f: round(float(cz.iloc[j][f]), 2) for f in FEATURES},
                                             "examples": d[lab == j].assign(dist=((X[lab == j] - C[j]) ** 2).sum(1)).nsmallest(3, "dist").label.tolist()}
                                  for j in range(k)}}

    # the other clusterers, compared with k-means by adjusted Rand index
    pl, med, cost = pam(X, k)
    cl = cure(X, k)
    bl = Birch(n_clusters=k, threshold=1.5).fit_predict(X)
    tags = np.c_[X[:, FEATURES.index("possession")] > .5, X[:, FEATURES.index("possession")] < -.5,
                 X[:, FEATURES.index("shots")] > .5, X[:, FEATURES.index("shots_against")] > .5,
                 X[:, FEATURES.index("goals")] > .5, X[:, FEATURES.index("conceded")] > .5,
                 X[:, FEATURES.index("clearances")] > .5, X[:, FEATURES.index("crosses")] > .5,
                 X[:, FEATURES.index("tackles")] > .5, X[:, FEATURES.index("fouls")] > .5]
    rl = rock(tags, k, theta=.5)
    res["agreement_with_kmeans_ari"] = {"PAM (k-medoids)": adjusted_rand_score(lab, pl), "CURE": adjusted_rand_score(lab, cl),
                                        "BIRCH": adjusted_rand_score(lab, bl), "ROCK (on 10 binary tags)": adjusted_rand_score(lab, rl)}
    res["pam_medoids"] = d.label.iloc[med].tolist()

    # DBSCAN: eps from the knee of the 5-NN distance curve
    kd = np.sort(knn_distance(X, 5))
    eps = float(np.percentile(kd, 90))
    db = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    res["dbscan"] = {"eps": eps, "min_samples": 5, "clusters": int(len(set(db)) - (-1 in db)), "noise": int((db == -1).sum())}

    # outliers: five scores, flag the top 5% of each, and call a performance an outlier when 3+ agree
    scores = {"z-score (max |z|)": z_max(X), "IQR fences (features outside)": iqr_flags(X).astype(float),
              "Mahalanobis": mahalanobis(X), "5-NN distance": knn_distance(X, 5), "LOF": lof(X, 10)}
    flags = pd.DataFrame({m: s >= np.quantile(s, .95) for m, s in scores.items()})
    d["votes"] = flags.sum(1) + (db == -1)
    d["mahal"] = scores["Mahalanobis"]; d["lof"] = scores["LOF"]
    top = d.sort_values(["votes", "mahal"], ascending=False).head(8)
    zdf = pd.DataFrame(X, columns=FEATURES)
    res["outliers"] = [{"performance": r.label, "date": r.date, "votes": int(r.votes), "of": 6, "cluster": r.cluster,
                        "why": {f: round(float(zdf.loc[i, f]), 1) for f in zdf.loc[i].abs().nlargest(3).index}}
                       for i, r in top.iterrows()]
    res["method_overlap"] = {m: int(flags[m].sum()) for m in flags}

    # the match on the 9th: where Arsenal and Real Madrid's performances sit
    am = d[d.team.isin(["Arsenal", "Real Madrid"])]
    res["arsenal_real"] = {t: {"styles": g.cluster.value_counts().to_dict(), "mean_possession": round(g.possession.mean(), 1),
                               "mean_shots": round(g.shots.mean(), 1), "goals": int(g.goals.sum()), "conceded": int(g.conceded.sum())}
                           for t, g in am.groupby("team")}

    # exam corner: k-means by hand on 6 performances, 2 features
    ex = d.sample(6, random_state=3)[["label", "possession", "shots"]].reset_index(drop=True)
    _, Ce, _, loge = kmeans(ex[["possession", "shots"]].to_numpy(float), 2, init=ex[["possession", "shots"]].to_numpy(float)[:2])
    res["exam"] = {"points": ex.round(1).to_dict("records"), "final_centroids": Ce.round(2).tolist(), "sse_by_iteration": loge}

    (ROOT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    d.to_csv(ROOT / "data" / "performances.csv", index=False)
    figures(d, X, lab, names, top, sweep)
    print(json.dumps({k: res[k] for k in ("kmeans", "agreement_with_kmeans_ari", "dbscan", "outliers", "arsenal_real")}, indent=1, default=float)[:4000])


def figures(d, X, lab, names, top, sweep):
    # PCA map of every performance
    Z = X - X.mean(0); U, S, Vt = np.linalg.svd(Z, full_matrices=False); P = Z @ Vt[:2].T
    var = (S ** 2 / (S ** 2).sum())[:2]
    cols = [BLUE, ORANGE, GREEN, PURPLE, "#ffd166", GREY]
    fig, ax = plt.subplots(figsize=(12, 8), facecolor=NAVY); ax.set_facecolor(NAVY)
    for j, n in enumerate(names):
        m = lab == j
        ax.scatter(P[m, 0], P[m, 1], s=28, color=cols[j], alpha=.75, label=f"{n} ({m.sum()})", lw=0)
    for i, r in top.iterrows():
        ax.scatter(P[i, 0], P[i, 1], s=160, facecolors="none", edgecolors=INK, lw=1.6)
        ax.annotate(f"{r.label}", (P[i, 0], P[i, 1]), xytext=(8, 6), textcoords="offset points", color=INK, fontsize=8.5)
    for i in d.index[d.team.isin(["Arsenal", "Real Madrid"])]:
        ax.scatter(P[i, 0], P[i, 1], s=50, marker="D", color="#ef0107" if d.team[i] == "Arsenal" else "#febe10", edgecolors=NAVY, lw=.8, zorder=5)
    ax.scatter([], [], marker="D", color="#ef0107", label="Arsenal"); ax.scatter([], [], marker="D", color="#febe10", label="Real Madrid")
    ax.set_xlabel(f"PC1 ({var[0]:.0%} of variance): more possession, passes and shots →", color=GREY)
    ax.set_ylabel(f"PC2 ({var[1]:.0%})", color=GREY); ax.tick_params(colors=GREY)
    for s in ax.spines.values(): s.set_color(GREY)
    ax.legend(facecolor=PANEL, edgecolor=GREY, labelcolor=INK, fontsize=9, loc="upper left")
    ax.set_title("Every Champions League performance this season: four styles, and the outliers (circled)", color=INK, loc="left", fontsize=14)
    fig.tight_layout(); fig.savefig(FIG / "outlier_map.png", dpi=150, facecolor=NAVY); plt.close(fig)

    fig, a1 = plt.subplots(figsize=(8, 4.5), facecolor=NAVY); a1.set_facecolor(NAVY)
    ks = list(sweep); a1.plot(ks, [sweep[k]["sse"] for k in ks], "-o", color=BLUE)
    a2 = a1.twinx(); a2.plot(ks, [sweep[k]["silhouette"] for k in ks], "-s", color=ORANGE)
    a1.set_xlabel("k", color=GREY); a1.set_ylabel("SSE", color=BLUE); a2.set_ylabel("silhouette", color=ORANGE)
    for a in (a1, a2):
        a.tick_params(colors=GREY); [s.set_color(GREY) for s in a.spines.values()]
    a1.set_title("Choosing k: the elbow (SSE) and the silhouette", color=INK, loc="left")
    fig.tight_layout(); fig.savefig(FIG / "choose_k.png", dpi=150, facecolor=NAVY); plt.close(fig)


if __name__ == "__main__":
    main()
