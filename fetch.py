"""Day 8 data: every Champions League 2026-27 match so far from ESPN's public API (scoreboard by day, then each summary)."""
import datetime as dt, gzip, json
from pathlib import Path
import requests
OUT = Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)
B = "https://site.api.espn.com/apis/site/v2/sports/soccer/uefa.champions/"
ev, d = {}, dt.date(2026, 9, 1)
while d <= dt.date.today():
    for e in requests.get(B + "scoreboard", params={"dates": d.strftime("%Y%m%d")}, timeout=60).json().get("events", []):
        ev[e["id"]] = e
    d += dt.timedelta(days=1)
summ = [requests.get(B + "summary", params={"event": i}, timeout=60).json() for i in ev]
json.dump({"events": list(ev.values()), "summaries": summ}, gzip.open(OUT / "ucl_raw.json.gz", "wt"))
print(len(ev), "matches")
