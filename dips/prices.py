"""Daily closes for completed trading days only, with gaps filled from hourly data."""
from __future__ import annotations

import datetime as dt

import exchange_calendars as xc
import pandas as pd

CAL = {"US": "XNYS", "CA": "XTSE"}
BENCH = {"US": "SPY", "CA": "XIU.TO"}
SETTLE = pd.Timedelta(minutes=30)
MIN_COVER = 0.90


def sessions(market: str, now: pd.Timestamp, n: int = 10) -> list[pd.Timestamp]:
    """The last n trading days that have fully closed (knows holidays and half days)."""
    start = (now - pd.Timedelta(days=40)).tz_localize(None).normalize()
    cal = xc.get_calendar(CAL[market], start=start)
    closes = cal.closes[cal.closes + SETTLE <= now]
    return list(closes.index[-n:])


def _download(tickers, chunk=100, **kw) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}

    def fetch(names, threads):
        df = yf.download(names, auto_adjust=False, group_by="ticker", threads=threads, progress=False, **kw)
        if df is None or df.empty:
            return
        for t in set(df.columns.get_level_values(0)):
            d = df[t].dropna(subset=["Close"])
            if len(d):
                out[t] = d

    for i in range(0, len(tickers), chunk):
        fetch(tickers[i:i + chunk], True)
    lost = [t for t in tickers if t not in out]
    if lost and len(lost) <= 25:            # a few dropped by a passing error; one at a time is safest
        fetch(lost, False)
    return out


def fill_gaps(daily: pd.DataFrame, hourly: pd.DataFrame | None, want: list[pd.Timestamp]) -> tuple[pd.DataFrame, list]:
    """Add missing sessions using the last hourly bar of that day."""
    missing = [d for d in want if d not in daily.index and d > daily.index[0]]
    if not missing or hourly is None or hourly.empty:
        return daily, []
    local = hourly.index.tz_convert("America/New_York")
    rows, filled = {}, []
    for d in missing:
        day = hourly[local.normalize().tz_localize(None) == d]
        if len(day) < 3:                    # too thin to trust as a close
            continue
        c = float(day["Close"].iloc[-1])
        before = daily[:d]
        ratio = float(before["Adj Close"].iloc[-1] / before["Close"].iloc[-1])
        rows[d] = {"Close": c, "Adj Close": c * ratio}
        filled.append(d)
    if rows:
        daily = pd.concat([daily, pd.DataFrame.from_dict(rows, orient="index")]).sort_index()
    return daily, filled


def pick_asof(frames: dict, tickers: list[str], want: list[pd.Timestamp]) -> tuple[pd.Timestamp, float]:
    """Newest completed session that at least 90% of the stocks have a price for."""
    for d in reversed(want):
        cover = sum(t in frames and d in frames[t].index for t in tickers) / max(len(tickers), 1)
        if cover >= MIN_COVER:
            return d, cover
    raise RuntimeError("no recent session has enough prices")


def load(universe: pd.DataFrame, now: pd.Timestamp, period="6y") -> dict:
    """Clean frames per ticker, plus the date each market's prices are really from."""
    names = universe.ticker.tolist()
    frames = _download(names + list(BENCH.values()) + ["CAD=X"], period=period, interval="1d", actions=True)
    fx = frames.pop("CAD=X", None)                         # Canadian dollars per US dollar
    want = {m: sessions(m, now) for m in CAL}
    market = {**dict(zip(universe.ticker, universe.market)), **{t: m for m, t in BENCH.items()}}
    for t, d in frames.items():
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        frames[t] = d[d.index <= want[market[t]][-1]]      # drop today's unfinished session
    frames = {t: d for t, d in frames.items() if len(d)}
    gaps = [t for t, d in frames.items() if any(s not in d.index for s in want[market[t]] if s > d.index[0])]
    hourly = _download(gaps, period="1mo", interval="1h") if gaps else {}
    filled = 0
    for t in gaps:
        frames[t], f = fill_gaps(frames[t], hourly.get(t), want[market[t]])
        filled += bool(f)
    info, missing = {}, []
    for m in CAL:
        mine = [t for t in names if market[t] == m]
        asof, _ = pick_asof(frames, mine, want[m])
        info[m] = {"asof": asof, "expected": want[m][-1]}
        for t in mine:
            if t not in frames or asof not in frames[t].index:
                missing.append(t)
                frames.pop(t, None)
            else:
                frames[t] = frames[t][:asof]
        frames[BENCH[m]] = frames[BENCH[m]][:asof]
    if fx is not None:
        fx.index = pd.DatetimeIndex(fx.index).tz_localize(None).normalize()
    return {"frames": frames, "fx": None if fx is None else fx["Close"], "markets": info,
            "missing": missing, "filled": filled}
