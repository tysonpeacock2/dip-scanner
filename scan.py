#!/usr/bin/env python3
"""Dip Scanner: finds sound businesses in the S&P 500 and TSX 60 that look temporarily cheap.

Runs after each weekday close (see .github/workflows/scan.yml) and writes the
files the dashboard reads. Ratings mean "worth researching", never "buy".
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import pandas as pd

from dips import fundamentals, prices, rules, universe

ROOT = Path(__file__).resolve().parent
DOCS, DATA = ROOT / "docs", ROOT / "data"
VERSION = 3                # raise when the rating rules change
LOG_GAP_DAYS = 90          # a stock is logged again only after this long off the list
ORDER = {"Strong": 0, "Watch": 1, "Avoid": 2, "": 3}


def read(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))


def r(x, n=4):
    return None if x is None else round(float(x), n)


def already_done(old: dict, now: pd.Timestamp) -> bool:
    """True if the last scan already has the newest completed session for both markets."""
    if old.get("version") != VERSION or old.get("status") != "ok":
        return False
    return all(old["markets"][m]["asof"] == str(prices.sessions(m, now)[-1].date()) for m in prices.CAL)


def sector_moves(sigs: dict, meta: dict) -> dict:
    df = pd.DataFrame([{"s": meta[t]["sector"], "r": s["ret63"]} for t, s in sigs.items()
                       if meta.get(t, {}).get("sector") and s["ret63"] is not None])
    if df.empty:
        return {}
    g = df.groupby("s")["r"]
    return g.median()[g.size() >= 5].to_dict()


def warnings_for(row: dict, val: dict) -> list[str]:
    """What stands between this stock and a Strong rating."""
    out = [c["text"] for c in row["checks"] if c["ok"] is not True]
    if val["ok"] is not True:
        out.append(val["text"])
    return out


def build(uni: pd.DataFrame, px: dict, meta: dict, funds: dict, earnings: dict, today: dt.date,
          notes: dict | None = None) -> list[dict]:
    frames = px["frames"]
    sigs = {t: s for t in uni.ticker if t in frames and (s := rules.price_signals(frames[t]["Close"]))}
    moves = sector_moves(sigs, meta)
    rows = []
    for u in uni.itertuples():
        t = u.ticker
        if t not in sigs:
            continue
        s, m, f = sigs[t], meta.get(t, {}), funds.get(t)
        row = {"ticker": t, "name": m.get("name") or u.fund_name, "sector": m.get("sector", ""),
               "industry": m.get("industry", ""), "market": u.market, "price": r(s["price"], 2),
               "high52": r(s["high52"], 2), "dd52": r(s["dd52"]), "rarity": r(s["rarity"], 3),
               "ret5": r(s["ret5"]), "ret63": r(s["ret63"]), "rsi": r(s["rsi"], 1), "vs200": r(s["vs200"]),
               "steady": s["steady"], "rating": ""}
        if rules.is_dip(s):
            kind = rules.kind_of(m.get("sector", ""), m.get("industry", ""))
            facts = f["f"] if f and m.get("sector") else {}
            checks = rules.business_checks(facts, kind)
            native = "CAD" if u.market == "CA" else "USD"
            cur, fx, known = (f or {}).get("currency"), None, True
            if cur and cur != native:
                if px["fx"] is None or {cur, native} != {"CAD", "USD"}:
                    known = False
                else:
                    fx = 1 / px["fx"] if cur == "USD" else px["fx"]
            sp = frames[t].get("Stock Splits")
            splits = [] if sp is None else [(str(d.date()), float(x)) for d, x in sp.items() if x and x == x]
            val = rules.valuation(facts if known else {}, kind, frames[t]["Close"], fx, splits)
            note = (notes or {}).get(t)
            note = note if note and note["until"] >= today.isoformat() else None
            if note or rules.spun_off(splits, today.isoformat()):
                val = {**val, "ok": None, "ratio": None, "text": note["text"] if note else
                       "Recently split off part of its business, so its price drop and past figures don't compare fairly"}
            row.update(rating=rules.rate(s, checks, val), checks=checks, valuation=val,
                       cause=rules.cause_hint(s["ret63"], moves.get(row["sector"])),
                       sector_ret63=r(moves.get(row["sector"])), earnings=earnings.get(t),
                       figures_from=(f or {}).get("fetched"))
            days = (dt.date.fromisoformat(row["earnings"]) - today).days if row["earnings"] else None
            row["earnings_soon"] = days is not None and 0 <= days <= rules.RULES["earnings_soon_days"]
            row["against"] = warnings_for(row, val)
        rows.append(row)
    rows.sort(key=lambda x: (ORDER[x["rating"]], len(x.get("against", [])),
                             (x.get("valuation") or {}).get("ratio") or 9, x["dd52"]))
    return rows


def update_log(log: list, rows: list, frames: dict, markets: dict) -> list:
    """Record each new dip the day it appears, then keep score against the market.

    Entries are never edited or removed, so the record can't flatter itself.
    """
    last = {}
    for e in log:
        last[e["ticker"], e["rating"]] = e
    for x in rows:
        if not x["rating"]:
            continue
        day = markets[x["market"]]["asof"]
        e = last.get((x["ticker"], x["rating"]))
        if e and (dt.date.fromisoformat(day) - dt.date.fromisoformat(e["last_seen"])).days <= LOG_GAP_DAYS:
            e["last_seen"] = max(day, e["last_seen"])
        else:
            log.append({"ticker": x["ticker"], "name": x["name"], "market": x["market"], "rating": x["rating"],
                        "date": day, "price": x["price"], "last_seen": day, "rules": VERSION})
    for e in log:
        own, bench = frames.get(e["ticker"]), frames.get(prices.BENCH[e["market"]])
        if own is None or bench is None:
            continue
        a, b = own["Adj Close"][e["date"]:], bench["Adj Close"][e["date"]:]
        if len(a) and len(b):
            e["ret"], e["market_ret"] = r(a.iloc[-1] / a.iloc[0] - 1), r(b.iloc[-1] / b.iloc[0] - 1)
            e["sessions"] = len(a) - 1
    return log


def mark_new(rows: list, log: list, old: dict, markets: dict) -> None:
    """New means first logged as Strong today, so a stock that slips off and back isn't new again.

    Nothing is new on the first scan after a rule change: the rules moved, not the stock.
    """
    strong = [x for x in rows if x["rating"] == "Strong"]
    if old.get("version") != VERSION:
        fresh = set()
    elif old.get("markets") == markets:                      # same session scanned again
        fresh = {x["ticker"] for x in old["rows"] if x.get("new")}
    else:
        moved = {m for m in markets if markets[m]["asof"] != old["markets"][m]["asof"]}
        fresh = {e["ticker"] for e in log if e["rating"] == "Strong" and e["market"] in moved
                 and e["date"] == markets[e["market"]]["asof"]}
    for x in strong:
        x["new"] = x["ticker"] in fresh


def main(argv=()) -> int:
    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_convert("America/Toronto").date()
    old = read(DOCS / "data.json", {})
    if "--force" not in argv and already_done(old, now):
        print("already up to date; nothing to do")
        return 0

    DATA.mkdir(exist_ok=True)
    uni, warnings = universe.load(DATA / "universe.json", today.isoformat())
    tries = 1 if "--no-wait" in argv else 3
    for i in range(tries):
        px = prices.load(uni, now)
        late = [m for m, v in px["markets"].items() if v["asof"] != v["expected"]]
        if not late:
            break
        print(f"prices late for {late} (try {i + 1})")
        if i < tries - 1:
            time.sleep(300)
    markets = {m: {"asof": str(v["asof"].date()), "expected": str(v["expected"].date())} for m, v in px["markets"].items()}
    for m in late:
        warnings.append(f"{'US' if m == 'US' else 'Canadian'} prices are from {markets[m]['asof']}; "
                        f"{markets[m]['expected']} isn't available yet.")
    if px["missing"]:
        warnings.append("No current price, so not scanned: " + ", ".join(px["missing"]) + ".")
    if len(px["missing"]) > 0.1 * len(uni):
        print("too many missing prices; keeping the last good scan", file=sys.stderr)
        return 1

    meta = fundamentals.labels(uni, DATA / "labels.json")
    sig = {t: rules.price_signals(px["frames"][t]["Close"]) for t in uni.ticker if t in px["frames"]}
    dips = [t for t, s in sig.items() if s and rules.is_dip(s)]
    funds, no_funds = fundamentals.load(dips, DATA / "fundamentals.json", today)
    if len(no_funds) > 0.1 * max(len(dips), 1):
        warnings.append(f"Company financials were unavailable for {len(no_funds)} of {len(dips)} dips, so they can't be rated Strong.")
    notes = read(DATA / "notes.json", {})
    first = build(uni, px, meta, funds, {}, today, notes)
    worth = [x["ticker"] for x in first if x["rating"] == "Strong"] + [x["ticker"] for x in first if x["rating"] == "Watch"][:40]
    known = {x["ticker"]: x["earnings"] for x in old.get("rows", [])       # if Yahoo refuses today
             if x.get("earnings") and x["earnings"] >= today.isoformat()}
    rows = build(uni, px, meta, funds, {**known, **fundamentals.next_earnings(worth, today)}, today, notes)

    log = update_log(read(DOCS / "log.json", []), rows, px["frames"], markets)
    mark_new(rows, log, old, markets)
    counts = {k: sum(x["rating"] == k for x in rows) for k in ("Strong", "Watch", "Avoid")}
    data = {
        "version": VERSION, "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "late" if late else "ok", "markets": markets, "warnings": warnings,
        "rules": rules.RULES, "counts": counts, "filled": px["filled"],
        "too_new": sorted(t for t, v in sig.items() if v is None),
        "universe": {m: int(sum(x["market"] == m for x in rows)) for m in ("US", "CA")}, "rows": rows,
    }
    write(DOCS / "data.json", data)
    write(DOCS / "log.json", log)
    write(DOCS / "picks.json", {          # small file the Morning Market Brief reads
        "generated_at": data["generated_at"], "status": data["status"], "markets": markets, "warnings": warnings,
        "counts": counts, "scanned": len(rows), "note": "Strong means worth researching, not a recommendation to buy.",
        "strong": [{**{k: x.get(k) for k in ("ticker", "name", "sector", "industry", "market", "price", "dd52", "ret63",
                                              "sector_ret63", "cause", "earnings", "new")},
                    "valuation": x["valuation"]["text"], "why": [c["text"] for c in x["checks"]]}
                   for x in rows if x["rating"] == "Strong"]})
    print(f"{markets} | {counts} | filled {px['filled']} | warnings {warnings}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
