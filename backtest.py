#!/usr/bin/env python3
"""How the PRICE rules would have done on past years, against owning everything equally.

Limits, which the dashboard also states: the business and valuation checks are
not tested (free data has too little history), and it uses today's stock lists.
That leaves out dips that ended in failure, and adds companies that joined
because they soared, so the results are a rough guide in either direction.
Run by hand; the rules are not tuned to this.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dips import prices, rules, universe

ROOT = Path(__file__).resolve().parent
HOLDS = {"6 months": 126, "1 year": 252, "2 years": 504}


def grids(adj: pd.DataFrame, close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The live rules, computed for every stock on every day using only the past."""
    dd = close / close.rolling(252, min_periods=60).max() - 1
    rarity = 1 - dd.rolling(1260, min_periods=500).rank(method="max", pct=True)
    low20 = close.rolling(20).min()
    since = close.eq(low20).astype(float).rolling(5).max()       # 1 if a 20-day low in the last 5 days
    steady = since.eq(0) & (close > close.rolling(10).mean())
    dip = (dd <= -rules.RULES["min_drop"]) & (rarity >= rules.RULES["min_rarity"])
    old = (dd <= -0.20) & (close < close.rolling(200).mean())
    return {"Old scanner's usual flag": old & dd.notna(), "New dip rule": dip, "New dip rule, price steadying": dip & steady}


def study(adj, close, step=21, start=1260) -> dict:
    flags, days, out = grids(adj, close), range(start, len(close), step), {}
    for label, h in HOLDS.items():
        fwd = adj.shift(-h) / adj - 1
        res = {}
        for name, g in flags.items():
            gaps, n, wins = [], 0, 0
            for i in days:
                f, pick = fwd.iloc[i], g.iloc[i] & fwd.iloc[i].notna()
                if pick.sum() < 3 or f.notna().sum() < 100:
                    continue
                base = f.mean()
                gaps.append((close.index[i], f[pick].mean() - base))
                n += int(pick.sum()); wins += int((f[pick] > base).sum())
            if not gaps:
                continue
            v = pd.Series(dict(gaps)); half = len(v) // 2
            res[name] = {"months": len(v), "picks": n, "edge": round(v.mean(), 4), "beat_rate": round(wins / n, 3),
                         "first_half": round(v.iloc[:half].mean(), 4), "second_half": round(v.iloc[half:].mean(), 4),
                         "months_ahead": round((v > 0).mean(), 3)}
        out[label] = res
    return {"from": str(close.index[start].date()), "to": str(close.index[-1].date()), "results": out}


def main() -> int:
    now = pd.Timestamp.now(tz="UTC")
    uni, _ = universe.load(ROOT / "data" / "universe.json", str(now.date()))
    fr = prices.load(uni, now, period="12y")["frames"]
    save(uni, fr)
    return 0


def save(uni, fr) -> dict:
    t = [x for x in uni.ticker if x in fr]
    adj = pd.DataFrame({x: fr[x]["Adj Close"] for x in t}).sort_index().ffill(limit=3)
    close = pd.DataFrame({x: fr[x]["Close"] for x in t}).sort_index().ffill(limit=3)
    res = {"run_on": dt.date.today().isoformat(), "stocks": len(t), **study(adj, close)}
    (ROOT / "docs" / "backtest.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    sys.exit(main())
