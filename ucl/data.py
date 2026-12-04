"""ESPN match summaries → one row per team per Champions League match (a 'performance')."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
STATS = {"possessionPct": "possession", "totalShots": "shots", "shotsOnTarget": "on_target", "totalPasses": "passes",
         "passPct": "pass_pct", "totalCrosses": "crosses", "totalLongBalls": "long_balls", "totalTackles": "tackles",
         "interceptions": "interceptions", "totalClearance": "clearances", "foulsCommitted": "fouls", "wonCorners": "corners",
         "saves": "saves", "blockedShots": "blocked", "offsides": "offsides"}
FEATURES = ["possession", "shots", "on_target", "passes", "pass_pct", "crosses", "long_balls", "tackles", "interceptions",
            "clearances", "fouls", "corners", "saves", "goals", "conceded", "shots_against", "on_target_against"]


def performances() -> pd.DataFrame:
    raw = json.load(gzip.open(DATA / "ucl_raw.json.gz"))
    date = {e["id"]: e["date"][:10] for e in raw["events"]}
    rows = []
    for s in raw["summaries"]:
        comp = s["header"]["competitions"][0]
        if not comp["status"]["type"]["completed"]:
            continue
        mid = s["header"]["id"]
        score = {c["team"]["id"]: int(c["score"]) for c in comp["competitors"]}
        side = {c["team"]["id"]: c["homeAway"] for c in comp["competitors"]}
        teams = s["boxscore"]["teams"]
        if len(teams) != 2:
            continue
        for me, op in ((teams[0], teams[1]), (teams[1], teams[0])):
            st = {x["name"]: x["displayValue"] for x in me["statistics"]}
            so = {x["name"]: x["displayValue"] for x in op["statistics"]}
            r = {"match": mid, "date": date.get(mid, ""), "team": me["team"]["displayName"], "opponent": op["team"]["displayName"],
                 "home": side[me["team"]["id"]] == "home", "goals": score[me["team"]["id"]], "conceded": score[op["team"]["id"]],
                 "shots_against": float(so.get("totalShots", "nan")), "on_target_against": float(so.get("shotsOnTarget", "nan"))}
            for k, v in STATS.items():
                try:
                    r[v] = float(st.get(k, "nan"))
                except ValueError:
                    r[v] = float("nan")
            r["pass_pct"] = r["pass_pct"] * 100 if r["pass_pct"] <= 1 else r["pass_pct"]
            rows.append(r)
    d = pd.DataFrame(rows).dropna(subset=FEATURES).reset_index(drop=True)
    d["label"] = d.team + " v " + d.opponent + " (" + d.goals.astype(str) + "-" + d.conceded.astype(str) + ")"
    return d
