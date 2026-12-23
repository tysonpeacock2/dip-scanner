"""Which stocks to scan: official index-fund holdings, cross-checked with Wikipedia.

SPY (State Street) decides the S&P 500 list and XIU (iShares) the TSX 60 list.
Wikipedia can raise a warning but never adds or removes a stock.
"""
from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import pandas as pd

SPY_URL = ("https://www.ssga.com/us/en/intermediary/library-content/products/"
           "fund-data/etfs/us/holdings-daily-us-en-spy.xlsx")
XIU_URL = ("https://www.blackrock.com/ca/investors/en/products/239832/ishares-sptsx-60-index-etf/"
           "1464253357814.ajax?fileType=csv&fileName=XIU_holdings&dataType=fund")
WIKI = {"US": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        "CA": "https://en.wikipedia.org/wiki/S%26P/TSX_60"}
UA = {"User-Agent": "Mozilla/5.0 (compatible; dip-scanner/2.0)"}
SIZE = {"US": (495, 510), "CA": (58, 62)}
MAX_CHANGE = {"US": 12, "CA": 4}
NAMES = {"US": "S&P 500", "CA": "TSX 60"}
TICKER = re.compile(r"^[A-Z]{1,5}([.\-/][A-Z]{1,2})?$")


def yahoo(t: str, market: str) -> str:
    return re.sub(r"[./]", "-", t) + (".TO" if market == "CA" else "")


def parse_spy(content: bytes) -> dict[str, str]:
    raw = pd.read_excel(io.BytesIO(content), header=None, dtype=str, keep_default_na=False)
    head = next(i for i, r in raw.iterrows() if r[0] == "Name" and r[1] == "Ticker")
    out = {}
    for _, r in raw.iloc[head + 1:].iterrows():
        if TICKER.match(r[1].strip()):
            out[yahoo(r[1].strip(), "US")] = r[0].strip().title()
    return out


def parse_xiu(text: str) -> dict[str, str]:
    lines = text.lstrip("\ufeff").splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("Ticker,"))
    out = {}
    for r in csv.DictReader(lines[start:]):        # csv, not pandas: "NA" is National Bank
        t = (r.get("Ticker") or "").strip()
        if r.get("Asset Class") == "Equity" and TICKER.match(t):
            out[yahoo(t, "CA")] = r["Name"].strip().title()
    return out


def parse_wiki(html: str, market: str) -> set[str]:
    for tbl in pd.read_html(io.StringIO(html), keep_default_na=False):
        col = next((c for c in tbl.columns if str(c).lower() in ("symbol", "ticker")), None)
        if col is not None and len(tbl) >= 50:
            return {yahoo(s, market) for t in tbl[col] if (s := str(t).split(":")[-1].strip())}
    return set()


def _get(url: str) -> bytes:
    import requests
    r = requests.get(url, headers=UA, timeout=40)
    r.raise_for_status()
    return r.content


def decide(market: str, fresh: dict | None, saved: dict, today: str) -> tuple[dict, list[str]]:
    """Accept the fresh list, or keep the last good one and say why."""
    good = saved.get("list", {})
    name = NAMES[market]
    if fresh is None:
        if not good:
            raise RuntimeError(f"no {name} list available")
        return saved, [f"The {name} list couldn't be refreshed; using the one from {saved['date']}."]
    lo, hi = SIZE[market]
    if not lo <= len(fresh) <= hi:
        if not good:
            raise RuntimeError(f"{name} list has {len(fresh)} names")
        return saved, [f"Today's {name} list had {len(fresh)} names, which looks wrong; using the one from {saved['date']}."]
    changed = sorted(set(fresh) ^ set(good)) if good else []
    if len(changed) > MAX_CHANGE[market]:
        seen = saved.get("pending", {})
        days = sorted(set(seen.get("days", []) if seen.get("changed") == changed else []) | {today})
        if len(days) < 3:                       # a real change is still there 3 days later
            return {**saved, "pending": {"changed": changed, "days": days}}, [
                f"{len(changed)} names changed in the {name} list at once; waiting to confirm before using it."]
    return {"date": today, "list": fresh}, []


def load(path: Path, today: str) -> tuple[pd.DataFrame, list[str]]:
    saved = json.loads(path.read_text()) if path.exists() else {}
    warnings, rows, out = [], [], {}
    for m, url, parse in (("US", SPY_URL, parse_spy),
                          ("CA", XIU_URL, lambda b: parse_xiu(b.decode("utf-8-sig")))):
        try:
            fresh = parse(_get(url))
        except Exception as exc:
            print(f"{NAMES[m]} list failed: {exc!r}")
            fresh = None
        out[m], w = decide(m, fresh, saved.get(m, {}), today)
        warnings += w
        try:
            wiki = parse_wiki(_get(WIKI[m]).decode(), m)
            diff = sorted(set(out[m]["list"]) ^ wiki) if wiki else []
            if diff:
                print(f"{NAMES[m]}: fund and Wikipedia differ on {diff}")
            if len(diff) > 6:
                warnings.append(f"The {NAMES[m]} fund list and Wikipedia disagree on {len(diff)} names.")
        except Exception as exc:
            print(f"Wikipedia cross-check skipped: {exc!r}")
        rows += [{"ticker": t, "fund_name": n, "market": m} for t, n in out[m]["list"].items()]
    path.write_text(json.dumps(out, indent=0, sort_keys=True))
    return pd.DataFrame(rows), warnings
