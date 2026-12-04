# Which Champions League performances are outliers?

**What a club would do with this:** an opposition analyst watches the outliers first. A team's average tells you its plan. The performances that sit far from everything else tell you what happens when the plan breaks, or when an opponent forces a different game. This project clusters every team-performance of the 2026-27 league phase so far into styles, then asks six outlier methods which performances don't belong anywhere. It ends with where Arsenal and Real Madrid sit before they meet on 9 December.

## Data

[ESPN's public match summaries](https://site.api.espn.com/apis/site/v2/sports/soccer/uefa.champions/scoreboard) for every completed Champions League match from matchday 1 to 5 (`fetch.py`):

- **90 matches, so 180 team-performances, by 36 teams.**
- **17 features per performance, all standardised:** possession, shots, shots on target, passes, pass accuracy, crosses, long balls, tackles, interceptions, clearances, fouls, corners, saves, goals, goals conceded, shots against and on target against.

## Method (`ucl/methods.py`)

- **Partitioning:**
  - **k-means (Lloyd's algorithm, by hand):** k-means++ seeding, with k chosen by looking at the SSE elbow and the silhouette for k = 2 to 7.
  - **PAM (k-medoids, by hand):** BUILD then SWAP.
- **Hierarchical:**
  - **CURE (by hand):** each cluster keeps 4 scattered representative points, shrunk 30% towards its mean.
  - **ROCK (by hand):** on 10 binary style tags (e.g. "possession high", "conceded high"). It works with neighbours at Jaccard ≥ 0.5, links counted as common neighbours, and a goodness measure.
- **BIRCH (CF-tree) and DBSCAN:** via scikit-learn. DBSCAN's ε comes from the 5-NN distance curve.
- **Outliers:** five scores, with z-score and LOF written out from their definitions:
  - max |z|;
  - features outside the IQR fences;
  - Mahalanobis distance;
  - 5-NN distance;
  - local outlier factor.

  Each method flags its top 5%. DBSCAN noise counts as a sixth vote, and a performance with **3 or more of 6 votes** is an outlier.

## Results (`python run.py`)

![Outlier map](figures/outlier_map.png)

**The four styles (k = 4, k-means):**

| Style | Performances | What it looks like (centroid) |
| --- | ---: | --- |
| Siege | 34 | +1.0 SD possession, +1.5 SD shots: e.g. Porto 4-1 Napoli, Man City 5-1 AEK |
| Control | 36 | Possession and passing without many shots, and few conceded: e.g. Arsenal 2-2 Bayern |
| Even contest | 65 | Slightly below average on the ball; +0.5 SD fouls and +0.4 SD tackles: e.g. Atlético 1-2 Liverpool |
| Low block | 45 | −1.0 SD possession, +0.6 SD clearances, +1.1 SD saves: e.g. Sabah 1-2 Dortmund |

**Be honest about k.**
- The silhouette peaks at k = 2 (0.18), and at k = 4 it is only 0.09.
- Team styles are a **continuum, not islands**.
- DBSCAN agrees: at any sensible ε it finds one dense blob (1 cluster, 1 noise point).
- So the four styles are a useful vocabulary, not a natural law.

**The methods disagree, in instructive ways (adjusted Rand index with k-means):**
- **PAM 0.33 and BIRCH 0.34:** similar centres, different boundaries.
- **CURE ≈ 0:** with no outlier removal and representatives shrunk only 30%, CURE behaves like single linkage. It chains 177 performances into one cluster and leaves three as singletons.
- **ROCK ≈ 0:** it sees only the binary tags, so it groups on different information altogether.

**The outliers (votes out of 6):**

| Performance | Votes | Why |
| --- | ---: | --- |
| Villarreal 1-0 Slavia Prague | 6 | +4.1 SD clearances while winning at home |
| Lens 1-9 Como | 5 | +4.6 SD goals conceded |
| Slavia Prague 0-1 Villarreal | 5 | +3.8 SD crosses and +2.9 SD corners, for nothing |
| Dortmund 1-1 Arsenal | 4 | Dortmund's +4.0 SD clearances and +2.6 SD shots faced |
| Como 9-1 Lens, PSV 0-1 Leipzig, PSG 4-2 Barcelona, Inter 3-4 Club Brugge | 3 | Inter: +2.6 SD shots, and they still lost |

Two matches put both sides on the list (Villarreal–Slavia and Lens–Como).

**Arsenal v Real Madrid, 9 December:**
- **Real Madrid:** 4 of their 5 performances were sieges, scoring 18 and conceding 8.
- **Arsenal:** a mix of sieges (2), control (2) and one even contest, scoring 9 and conceding 4.
- Both average 19.6 shots a game.
- Someone has to give up the ball. Real's one low-block game (35.6% possession against Inter) is the template if it's them.

## Limitations

- These are team-level box-score stats only, with no xG or event data, so "siege" means volume, not quality.
- Five matchdays is a small sample.
- The two sides of a match are mirror images (shots for vs shots against), which ties some performances together.

## Exam corner

- **k-means by hand:** `results.json → exam` runs it on 6 performances and 2 features (possession, shots), starting from the first two points as centroids, and logs the SSE every iteration. That's the same layout as mock-paper Q2.
- **Outlier definitions:**
  - IQR fences are Q1 − 1.5·IQR and Q3 + 1.5·IQR.
  - LOF compares a point's local reachability density with its neighbours'. LOF ≈ 1 is normal, and LOF ≫ 1 is an outlier.

## Rebuild

```
pip install -r requirements.txt
python fetch.py && python run.py && pytest
```
