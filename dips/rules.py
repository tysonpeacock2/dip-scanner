"""The rules: what counts as a dip, a sound business, a fair price and a rating.

Pure functions only (no network), so every rule can be tested. The thresholds
were chosen before looking at any backtest and should not be tuned to one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ------------------------------------------------------------ thresholds --
RULES = {
    "min_drop": 0.15,          # at least 15% below the 52-week high...
    "min_rarity": 0.80,        # ...and deeper than 80% of the stock's own last 5 years
    "cheap_vs_own": 0.90,      # valuation at least 10% under its own usual level
    "max_debt": 3.5,           # net debt / yearly EBITDA
    "max_debt_heavy": 6.5,     # same, for utilities, pipelines, telecoms, real estate
    "min_cover": 3.0,          # operating profit / interest
    "min_cover_heavy": 1.8,
    "min_roe": 0.09,           # banks and insurers: return on equity
    "holding_profit": 0.85,    # profit now vs. average of the last 3 years
    "holding_revenue": 0.95,   # revenue now vs. last full year
    "earnings_soon_days": 14,
}


# ---------------------------------------------------------------- prices --
def rsi_wilder(close: pd.Series, n: int = 14) -> pd.Series:
    """Relative Strength Index with Wilder's smoothing."""
    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    rsi = rsi.where(avg_loss != 0, 100.0)
    return rsi.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)


def price_signals(close: pd.Series) -> dict | None:
    """Everything the rules need from one series of daily closes."""
    close = close.dropna()
    if len(close) < 60:
        return None
    price = float(close.iloc[-1])
    drop = close / close.rolling(252, min_periods=60).max() - 1
    dd = float(drop.iloc[-1])
    past = drop.dropna().iloc[-1260:]
    rarity = float((past > dd).mean()) if len(past) >= 500 else None

    def ret(n):
        return price / float(close.iloc[-1 - n]) - 1 if len(close) > n else None

    last20 = close.iloc[-20:].to_numpy()
    days_since_low = int(len(last20) - 1 - np.flatnonzero(last20 == last20.min())[-1])
    sma200 = float(close.iloc[-200:].mean()) if len(close) >= 200 else None
    rsi = float(rsi_wilder(close).iloc[-1])
    return {
        "price": price,
        "high52": float(close.iloc[-252:].max()),
        "dd52": dd,
        "rarity": rarity,
        "ret5": ret(5),
        "ret63": ret(63),
        "rsi": None if np.isnan(rsi) else rsi,
        "vs200": price / sma200 - 1 if sma200 else None,
        "steady": bool(days_since_low >= 5 and price > close.iloc[-10:].mean()),
    }


def is_dip(sig: dict) -> bool:
    """A big drop that is also unusual for this particular stock."""
    if sig["dd52"] > -RULES["min_drop"]:
        return False
    if sig["rarity"] is None:                       # short history: ask for more
        return sig["dd52"] <= -0.20
    return sig["rarity"] >= RULES["min_rarity"]


# -------------------------------------------------------------- business --
def kind_of(sector: str, industry: str) -> str:
    """Which set of business checks fits this company."""
    s, i = (sector or "").lower(), (industry or "").lower()
    if s.startswith("financial"):
        return "standard" if "financial data" in i else "financial"
    if "reit" in i:
        return "reit"
    if s == "utilities" or "midstream" in i or "telecom" in i:
        return "heavy"
    return "standard"


def _years(f: dict, key: str) -> list[float]:
    return [v for _, v in f.get("annual" + key, [])]


def _now(f: dict, key: str) -> float | None:
    """Last twelve months if reported, else the latest full year."""
    t, a = f.get("trailing" + key, []), f.get("annual" + key, [])
    if t and (not a or t[-1][0] >= a[-1][0]):
        return t[-1][1]
    return a[-1][1] if a else None


def _latest(f: dict, key: str) -> float | None:
    rows = sorted(f.get("annual" + key, []) + f.get("quarterly" + key, []))
    return rows[-1][1] if rows else None


def _check(key, name, ok, good, bad):
    if ok is None:
        return {"key": key, "name": name, "ok": None, "text": f"{name}: no reliable data"}
    return {"key": key, "name": name, "ok": bool(ok), "text": good if ok else bad}


def business_checks(f: dict, kind: str) -> list[dict]:
    """Four pass/fail/unknown checks on whether the business is sound."""
    R, out = RULES, []
    heavy = kind in ("heavy", "reit")

    # 1. Makes money
    pk = "OperatingCashFlow" if kind == "reit" else "NetIncomeCommonStockholders"
    ys, now = _years(f, pk)[-4:], _now(f, pk)
    ok = None
    if now is not None and len(ys) >= 3:
        need = len(ys) if kind == "financial" else len(ys) - 1
        ok = now > 0 and sum(y > 0 for y in ys) >= need
    out.append(_check("profit", "Profit", ok,
                      f"Profitable now and in {sum(y > 0 for y in ys)} of the last {len(ys)} years",
                      "Losing money now" if (now or 0) <= 0 else
                      f"Lost money in {sum(y <= 0 for y in ys)} of the last {len(ys)} years"))

    if kind == "financial":
        ni, eq = _now(f, "NetIncomeCommonStockholders"), _latest(f, "CommonStockEquity")
        roe = ni / eq if ni is not None and eq and eq > 0 else None
        out.append(_check("returns", "Return on equity", None if roe is None else roe >= R["min_roe"],
                          f"Earns a healthy {roe or 0:.0%} on shareholders' money",
                          f"Earns only {roe or 0:.0%} on shareholders' money"))
        ey = _years(f, "CommonStockEquity")
        ok = None if eq is None or not ey else eq >= 0.95 * ey[-1]
        out.append(_check("capital", "Financial cushion", ok,
                          "Its financial cushion is holding or growing",
                          "Its financial cushion is shrinking"))
    else:
        # 2. Brings in cash
        ck = "OperatingCashFlow" if heavy else "FreeCashFlow"
        ys, now = _years(f, ck)[-4:], _now(f, ck)
        ok = None
        if now is not None and len(ys) >= 3:
            ok = now > 0 and sum(y > 0 for y in ys) >= len(ys) - 1
        what = "from operations" if heavy else "after investing in itself"
        out.append(_check("cash", "Cash flow", ok, f"Brings in cash {what}",
                          f"Doesn't reliably bring in cash {what}"))
        # 3. Can carry its debt
        debt, cash = _latest(f, "TotalDebt"), _latest(f, "CashCashEquivalentsAndShortTermInvestments")
        ebitda, op, interest = (_now(f, k) for k in ("NormalizedEBITDA", "OperatingIncome", "InterestExpense"))
        ok, good, bad = None, "", ""
        if debt is not None and cash is not None and ebitda is not None:
            net = debt - cash
            cap, cov = (R["max_debt_heavy"], R["min_cover_heavy"]) if heavy else (R["max_debt"], R["min_cover"])
            if net <= 0:
                ok, good = True, "Has more cash than debt"
            elif ebitda <= 0:
                ok, bad = False, "Has debt but no operating earnings to carry it"
            else:
                ratio = net / ebitda
                ok = ratio <= cap
                good = f"Debt looks manageable ({ratio:.1f}x yearly operating earnings)"
                bad = f"Heavy debt ({ratio:.1f}x yearly operating earnings)"
                if ok and op is not None and interest and op / interest < cov:
                    ok, bad = False, f"Interest eats a lot of its profit (covered {op / interest:.1f}x)"
        out.append(_check("debt", "Debt", ok, good, bad))

    # 4. Still earning what it used to (guards against value traps)
    hk = "NetIncomeCommonStockholders" if kind == "financial" else "OperatingIncome"
    ys, now = _years(f, hk)[-3:], _now(f, hk)
    ry, rnow = _years(f, "OperatingRevenue"), _now(f, "OperatingRevenue")
    ok, bad = None, ""
    if now is not None and len(ys) == 3 and rnow is not None and ry:
        avg = sum(ys) / 3
        p_ok, r_ok = now > 0 and now >= R["holding_profit"] * avg, rnow >= R["holding_revenue"] * ry[-1]
        ok = p_ok and r_ok
        bad = (f"Profit is {1 - now / avg:.0%} below its 3-year average" if not p_ok and avg > 0
               else "Profit is falling" if not p_ok else f"Sales are down {1 - rnow / ry[-1]:.0%} from last year")
    out.append(_check("holding", "Holding up", ok, "Sales and profit are holding up", bad))
    return out


# ------------------------------------------------------------- valuation --
def _split_fix(shares: float, latest: float, splits: list, date: str) -> float:
    """Old share counts may predate a split that prices are already adjusted for."""
    factor = float(np.prod([r for d, r in splits if d > date] or [1.0]))
    if factor != 1 and abs(latest / (shares * factor) - 1) < abs(latest / shares - 1):
        return shares * factor
    return shares


def valuation(f: dict, kind: str, close: pd.Series, fx: pd.Series | None, splits=()) -> dict:
    """Today's valuation against the company's own usual level.

    Banks and insurers: price to book value. Everyone else: enterprise value to
    EBITDA, which one-off gains and losses distort far less than P/E.
    """
    close = close.dropna()
    price = float(close.iloc[-1])
    none = {"ok": None, "ratio": None, "now": None, "usual": None, "measure": None,
            "text": "Valuation: no reliable data"}

    def at(s, date):
        s = s[: pd.Timestamp(date)]
        return float(s.iloc[-1]) if len(s) else None

    if kind == "financial":
        rows = sorted(set(map(tuple, f.get("quarterlyPbRatio", []))))
        hist = [v for _, v in sorted(set(map(tuple, f.get("annualPbRatio", []) + f.get("quarterlyPbRatio", [])))) if v > 0]
        if not rows or len(hist) < 4 or at(close, rows[-1][0]) is None:
            return none
        now, usual, measure = rows[-1][1] * price / at(close, rows[-1][0]), float(np.median(hist)), "price to book value"
    else:
        measure = "company value to yearly operating earnings"
        shares_y = dict(map(tuple, f.get("annualOrdinarySharesNumber", [])))
        debt_y, cash_y, e_y = (dict(map(tuple, f.get("annual" + k, []))) for k in
                               ("TotalDebt", "CashCashEquivalentsAndShortTermInvestments", "NormalizedEBITDA"))
        latest = _latest(f, "OrdinarySharesNumber")
        if not latest:
            return none
        hist = []
        for d, e in e_y.items():
            p = at(close, d)
            if e > 0 and p and all(d in m for m in (shares_y, debt_y, cash_y)):
                rate = at(fx, d) if fx is not None else 1.0
                sh = _split_fix(shares_y[d], latest, list(splits), d)
                hist.append((p * rate * sh + debt_y[d] - cash_y[d]) / e)
        e, debt, cash = _now(f, "NormalizedEBITDA"), _latest(f, "TotalDebt"), _latest(f, "CashCashEquivalentsAndShortTermInvestments")
        if len(hist) < 3 or not e or e <= 0 or debt is None or cash is None:
            return none
        rate = float(fx.iloc[-1]) if fx is not None else 1.0
        now, usual = (price * rate * latest + debt - cash) / e, float(np.median(hist))
    if now <= 0 or usual <= 0 or not 0.1 < now / usual < 10:    # implausible: don't trust it
        return none
    ratio = now / usual
    ok = ratio <= RULES["cheap_vs_own"]
    text = (f"Priced {1 - ratio:.0%} below its usual level" if ratio < 1 else f"Priced {ratio - 1:.0%} above its usual level")
    return {"ok": ok, "ratio": round(ratio, 3), "now": round(now, 1), "usual": round(usual, 1), "measure": measure,
            "text": text + ("" if ok or ratio >= 1 else ", not clearly cheap")}


def spun_off(splits, today: str, days: int = 550) -> str | None:
    """Date of a recent spin-off. Yahoo records these as odd "splits" such as 1.241."""
    for d, r in reversed(list(splits)):
        x = r if r >= 1 else 1 / r
        ordinary = any(abs(x * k - round(x * k)) < 0.002 for k in (1, 2))      # 2:1, 3:2, 1:10...
        if not ordinary and (pd.Timestamp(today) - pd.Timestamp(d)).days <= days:
            return d
    return None


# ---------------------------------------------------------------- rating --
def rate(sig: dict, checks: list[dict], val: dict) -> str:
    """Strong, Watch or Avoid. Missing data can never earn a Strong.

    Whether the price has steadied is shown but doesn't count: it flips within
    days, which says little about a holding meant to last years.
    """
    if not is_dip(sig):
        return ""
    fails = [c for c in checks if c["ok"] is False]
    if len(fails) >= 2 or any(c["key"] == "profit" for c in fails):
        return "Avoid"
    if len(checks) == 4 and all(c["ok"] is True for c in checks) and val["ok"] is True:
        return "Strong"
    return "Watch"


def cause_hint(ret63: float | None, sector_ret63: float | None) -> str:
    """Did the stock fall with its sector, or on its own?"""
    if ret63 is None or sector_ret63 is None or ret63 > -0.05:
        return ""
    if sector_ret63 <= ret63 / 2:
        return "sector"
    return "own"
