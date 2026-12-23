"""Company financials, sector labels and earnings dates from Yahoo Finance."""
from __future__ import annotations

import datetime as dt
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = ["NetIncomeCommonStockholders", "FreeCashFlow", "OperatingCashFlow", "OperatingIncome",
        "InterestExpense", "NormalizedEBITDA", "OperatingRevenue"]
BALANCE = ["TotalDebt", "CashCashEquivalentsAndShortTermInvestments", "CommonStockEquity",
           "OrdinarySharesNumber", "PbRatio"]
TYPES = ([p + k for p in ("annual", "trailing") for k in BASE]
         + [p + k for p in ("annual", "quarterly") for k in BALANCE])
HOST = "https://query2.finance.yahoo.com"
FRESH_DAYS, MAX_DAYS = 3, 45


def _client():
    from yfinance.data import YfData
    return YfData()


def fetch_one(client, t: str) -> dict | None:
    r = client.get(f"{HOST}/ws/fundamentals-timeseries/v1/finance/timeseries/{t}",
                   params={"symbol": t, "type": ",".join(TYPES), "period1": 1500000000, "period2": int(time.time())})
    r.raise_for_status()
    out, cur = {}, None
    for e in r.json()["timeseries"]["result"]:
        k = e["meta"]["type"][0]
        rows = sorted((v["asOfDate"], v["reportedValue"]["raw"]) for v in e.get(k, []) if v)
        if rows:
            out[k] = rows
        if k == "annualNetIncomeCommonStockholders":
            cur = next((v["currencyCode"] for v in reversed(e.get(k, [])) if v), None)
    return {"currency": cur, "f": out} if out else None


def load(tickers: list[str], cache: Path, today: dt.date) -> tuple[dict, list[str]]:
    """Financials for these tickers. Old cached figures are used only up to 45 days."""
    saved = json.loads(cache.read_text()) if cache.exists() else {}

    def age(t):
        return (today - dt.date.fromisoformat(saved[t]["fetched"])).days if t in saved else 10 ** 6

    todo = [t for t in tickers if age(t) >= FRESH_DAYS]
    if todo:
        client = _client()

        def work(t):
            for wait in (0, 3):
                time.sleep(wait)
                try:
                    return t, fetch_one(client, t)
                except Exception as exc:
                    err = exc
            print(f"financials failed for {t}: {err!r}")
            return t, None

        with ThreadPoolExecutor(4) as ex:
            for t, got in ex.map(work, todo):
                if got:
                    saved[t] = {"fetched": today.isoformat(), **got}
    saved = {t: v for t, v in saved.items() if age(t) <= MAX_DAYS}
    cache.write_text(json.dumps(saved, separators=(",", ":"), sort_keys=True))
    return {t: saved[t] for t in tickers if t in saved}, [t for t in tickers if t not in saved]


def labels(universe, cache: Path) -> dict:
    """Name, sector and industry, in one consistent set of names for both countries."""
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [t for t in universe.ticker if not saved.get(t, {}).get("sector")]
    if todo:
        client = _client()

        def work(t):
            try:
                r = client.get(f"{HOST}/v1/finance/search", params={"q": t, "quotesCount": 5, "newsCount": 0})
                q = next((x for x in r.json().get("quotes", []) if x.get("symbol") == t), {})
                return t, {"name": q.get("longname") or q.get("shortname") or "",
                           "sector": q.get("sector") or "", "industry": q.get("industry") or ""}
            except Exception as exc:
                print(f"label failed for {t}: {exc!r}")
                return t, None

        with ThreadPoolExecutor(4) as ex:
            saved.update({t: v for t, v in ex.map(work, todo) if v})
        cache.write_text(json.dumps(saved, indent=0, sort_keys=True))
    return saved


def next_earnings(tickers: list[str], today: dt.date) -> dict[str, str]:
    """Next earnings date where Yahoo will say. Best effort: gives up if refused."""
    import yfinance as yf
    out, misses = {}, 0
    for t in tickers:
        if misses >= 3:
            print("earnings dates unavailable; skipping the rest")
            break
        try:
            days = [d for d in (yf.Ticker(t).calendar or {}).get("Earnings Date", []) if d >= today]
            misses = 0
            if days:
                out[t] = min(days).isoformat()
        except Exception as exc:
            misses += 1
            print(f"earnings date failed for {t}: {exc!r}")
    return out
