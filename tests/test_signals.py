"""Rules and data-handling tests. Offline: run with `pytest`."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scan
from dips import prices, rules, universe

END = "2026-12-22"


def series(vals, end=END):
    return pd.Series(np.asarray(vals, float), index=pd.bdate_range(end=end, periods=len(vals)))


def slump(n=1400, drop=0.3, rebound=0.0):
    """A long gentle climb, a fall, then an optional recovery."""
    up = 100 * np.cumprod(np.full(n, 1.0003))
    down = up[-1] * np.linspace(1, 1 - drop, 40)
    back = down[-1] * np.linspace(1, 1 + rebound, 15) if rebound else []
    return series(np.r_[up, down, back])


def years(*v, end=2025):
    return [(f"{end - len(v) + 1 + i}-12-31", float(x)) for i, x in enumerate(v)]


def company(**over):
    f = {
        "annualNetIncomeCommonStockholders": years(90, 95, 100, 110), "trailingNetIncomeCommonStockholders": [("2026-09-30", 115.0)],
        "annualFreeCashFlow": years(80, 90, 95, 100), "trailingFreeCashFlow": [("2026-09-30", 105.0)],
        "annualOperatingCashFlow": years(120, 125, 130, 140), "trailingOperatingCashFlow": [("2026-09-30", 145.0)],
        "annualOperatingIncome": years(130, 135, 140, 150), "trailingOperatingIncome": [("2026-09-30", 155.0)],
        "annualNormalizedEBITDA": years(150, 160, 170, 180), "trailingNormalizedEBITDA": [("2026-09-30", 190.0)],
        "annualOperatingRevenue": years(900, 950, 1000, 1050), "trailingOperatingRevenue": [("2026-09-30", 1080.0)],
        "annualInterestExpense": years(10, 10, 10, 10), "annualTotalDebt": years(200, 200, 200, 200),
        "annualCashCashEquivalentsAndShortTermInvestments": years(50, 50, 50, 50),
        "annualOrdinarySharesNumber": years(10, 10, 10, 10), "annualCommonStockEquity": years(500, 550, 600, 650),
    }
    return {**f, **over}


def ok(checks):
    return {c["key"]: c["ok"] for c in checks}


# ---- dips ----
def test_steady_climb_is_not_a_dip():
    assert not rules.is_dip(rules.price_signals(series(100 * np.cumprod(np.full(1400, 1.0003)))))


def test_unusual_drop_is_a_dip_and_steadying_needs_a_recovery():
    falling, back = rules.price_signals(slump()), rules.price_signals(slump(rebound=0.05))
    assert rules.is_dip(falling) and not falling["steady"]
    assert rules.is_dip(back) and back["steady"]


def test_drop_that_is_normal_for_the_stock_is_not_a_dip():
    wave = 100 * (1 - 0.2 * (1 - np.cos(np.arange(1500) / 20)))       # swings 40% all the time
    s = rules.price_signals(series(wave)[:-25])
    s = {**s, "dd52": -0.18, "rarity": 0.45}
    assert not rules.is_dip(s)


def test_rsi_matches_independent_calculation():
    x = 100 * np.cumprod(1 + np.random.default_rng(7).normal(0, 0.02, 250))
    d = np.diff(x); g, l = np.clip(d, 0, None), np.clip(-d, 0, None)
    ag, al = g[:14].mean(), l[:14].mean()
    for i in range(14, len(d)):
        ag, al = (ag * 13 + g[i]) / 14, (al * 13 + l[i]) / 14
    assert abs(rules.rsi_wilder(series(x)).iloc[-1] - (100 - 100 / (1 + ag / al))) < 0.5


# ---- business ----
def test_sound_company_passes_everything():
    assert set(ok(rules.business_checks(company(), "standard")).values()) == {True}


def test_each_problem_is_caught():
    c = lambda **o: ok(rules.business_checks(company(**o), "standard"))
    assert c(trailingNetIncomeCommonStockholders=[("2026-09-30", -5.0)])["profit"] is False
    assert c(trailingFreeCashFlow=[("2026-09-30", -5.0)])["cash"] is False
    assert c(annualTotalDebt=years(900, 900, 900, 900))["debt"] is False
    assert c(trailingOperatingIncome=[("2026-09-30", 60.0)])["holding"] is False
    assert c(trailingOperatingRevenue=[("2026-09-30", 900.0)])["holding"] is False


def test_utilities_get_more_room_on_debt_and_banks_get_their_own_checks():
    big = company(annualTotalDebt=years(1000, 1000, 1000, 1000), trailingFreeCashFlow=[("2026-09-30", -50.0)])
    assert ok(rules.business_checks(big, "standard"))["debt"] is False
    assert set(ok(rules.business_checks(big, "heavy")).values()) == {True}
    assert set(ok(rules.business_checks(company(), "financial"))) == {"profit", "returns", "capital", "holding"}
    assert rules.kind_of("Financial Services", "Banks—Diversified") == "financial"
    assert rules.kind_of("Real Estate", "REIT—Retail") == "reit"
    assert rules.kind_of("Energy", "Oil & Gas Midstream") == "heavy"


# ---- valuation and rating ----
def test_valuation_against_own_history_with_split_and_currency():
    flat = series(np.full(1500, 100.0))
    v = rules.valuation(company(), "standard", flat, None)
    assert v["ratio"] < 1 and v["now"] == round((1000 + 150) / 190, 1)
    cheap = flat.copy(); cheap.iloc[-30:] = 60
    assert rules.valuation(company(), "standard", cheap, None)["ok"] is True
    fx = series(np.full(1500, 0.5))
    assert rules.valuation(company(), "standard", flat, fx)["now"] == round((500 + 150) / 190, 1)
    split = company(annualOrdinarySharesNumber=years(5, 5, 5, 10))
    a = rules.valuation(split, "standard", flat, None, [("2025-06-01", 2.0)])
    assert a["usual"] == v["usual"]


def test_only_a_complete_clean_picture_is_strong():
    good, val = rules.business_checks(company(), "standard"), {"ok": True}
    steady, falling = rules.price_signals(slump(rebound=0.05)), rules.price_signals(slump())
    assert rules.rate(steady, good, val) == "Strong"
    assert not falling["steady"] and rules.rate(falling, good, val) == "Strong"      # steadying is shown, not scored
    assert rules.rate(steady, good, {"ok": None}) == "Watch"
    assert rules.rate(steady, rules.business_checks({}, "standard"), val) == "Watch"      # no data is never Strong
    assert rules.rate(steady, [{**good[0], "ok": False}] + good[1:], val) == "Avoid"


def test_new_means_first_time_strong_not_back_again():
    day = lambda d: {"US": {"asof": d}, "CA": {"asof": "2026-12-24"}}
    rows = [{"ticker": t, "rating": "Strong", "market": m} for t, m in (("BACK", "US"), ("FIRST", "US"), ("CAN.TO", "CA"))]
    log = [{"ticker": "BACK", "rating": "Strong", "market": "US", "date": "2026-12-22"},
           {"ticker": "FIRST", "rating": "Strong", "market": "US", "date": "2026-12-28"},
           {"ticker": "CAN.TO", "rating": "Strong", "market": "CA", "date": "2026-12-24"}]
    new = lambda: [x["ticker"] for x in rows if x["new"]]
    scan.mark_new(rows, log, {"version": scan.VERSION, "markets": day("2026-12-24"), "rows": []}, day("2026-12-28"))
    assert new() == ["FIRST"]                       # Canada was closed, so its stock isn't new a second time
    scan.mark_new(rows, log, {"version": scan.VERSION - 1, "markets": day("2026-12-24"), "rows": []}, day("2026-12-28"))
    assert new() == []
    scan.mark_new(rows, log, {"version": scan.VERSION, "markets": day("2026-12-28"), "rows": [{"ticker": "FIRST", "new": True}]}, day("2026-12-28"))
    assert new() == ["FIRST"]


def test_spin_offs_are_told_apart_from_ordinary_splits():
    spin = lambda r, d="2026-06-01": rules.spun_off([(d, r)], END)
    assert spin(1.241) and spin(0.9535) and spin(2.39)
    assert not any(spin(r) for r in (2.0, 1.5, 5.0, 0.1, 1 / 3, 25.0))
    assert not spin(1.241, "2024-01-01")


# ---- lists ----
XIU = '''\ufeffFund Holdings as of,"Dec 22, 2026"
 
Ticker,Name,Sector,Asset Class,Market Value
"RY","ROYAL BANK","Financials","Equity","1"
"NA","NATIONAL BANK OF CANADA","Financials","Equity","1"
"TECK.B","TECK","Materials","Equity","1"
"CAD","CAD CASH","Cash and/or Derivatives","Cash","1"
"2299955D","CONSTELLATION SOFTWARE INC","Information Technology","Equity","0.98"
'''


def test_national_bank_survives_and_cash_does_not():
    assert set(universe.parse_xiu(XIU)) == {"RY.TO", "NA.TO", "TECK-B.TO"}
    html = "<table><tr><th>Symbol</th></tr>" + "<tr><td>NA</td></tr>" * 60 + "</table>"
    assert universe.parse_wiki(html, "CA") == {"NA.TO"}


def test_bad_or_suspicious_lists_keep_the_last_good_one():
    good = {"date": "2026-12-01", "list": {f"T{i}.TO": "x" for i in range(60)}}
    kept, w = universe.decide("CA", {"A.TO": "x"}, good, "2026-12-02"); assert kept is good and w
    kept, w = universe.decide("CA", None, good, "2026-12-02"); assert kept is good and w
    other = {f"T{i}.TO": "x" for i in range(10, 70)}
    state = good
    for day, accepted in (("2026-12-02", False), ("2026-12-02", False), ("2026-12-03", False), ("2026-12-04", True)):
        state, _ = universe.decide("CA", other, state, day)
        assert (state["list"] == other) is accepted


# ---- dates and gaps ----
def test_only_finished_sessions_count():
    t = lambda s: pd.Timestamp(s, tz="America/New_York").tz_convert("UTC")
    last = lambda m, s: str(prices.sessions(m, t(s))[-1].date())
    assert last("US", "2026-12-15 11:08") == "2026-12-14"        # mid-day scan
    assert last("US", "2026-12-22 16:45") == "2026-12-22"
    assert last("US", "2026-12-24 13:45") == "2026-12-24"        # half day
    assert last("US", "2026-11-26 20:00") == "2026-11-25"        # US Thanksgiving
    assert last("CA", "2026-11-26 20:00") == "2026-11-26"        # open in Canada


def test_missing_day_is_filled_from_hourly_prices():
    idx = pd.DatetimeIndex(["2026-12-18", "2026-12-21"])
    daily = pd.DataFrame({"Close": [99.0, 100.0], "Adj Close": [99.0, 100.0]}, index=idx)
    h = pd.DataFrame({"Close": np.arange(101.0, 108.0)},
                     index=pd.date_range("2026-12-22 09:30", periods=7, freq="h", tz="America/New_York").tz_convert("UTC"))
    out, filled = prices.fill_gaps(daily, h, [idx[1], pd.Timestamp("2026-12-22")])
    assert out["Close"].iloc[-1] == 107 and filled == [pd.Timestamp("2026-12-22")]


def test_date_shown_is_the_date_most_prices_have():
    d = [pd.Timestamp("2026-12-21"), pd.Timestamp("2026-12-22")]
    old, new = pd.DataFrame({"Close": [1]}, index=d[:1]), pd.DataFrame({"Close": [1, 1]}, index=d)
    f = {f"T{i}": old for i in range(99)} | {"X": new}
    assert prices.pick_asof(f, list(f), d)[0] == d[0]            # one fresh stock can't change the date


# ---- track record ----
def test_log_keeps_first_price_and_scores_against_the_market():
    m = {"US": {"asof": "2026-12-21"}, "CA": {"asof": "2026-12-21"}}
    row = {"ticker": "A", "name": "A", "market": "US", "rating": "Strong", "price": 100.0}
    f = lambda *v: pd.DataFrame({"Adj Close": v}, index=pd.bdate_range("2026-12-21", periods=len(v)))
    log = scan.update_log([], [row], {"A": f(100.0), "SPY": f(50.0)}, m)
    m2 = {k: {"asof": "2026-12-22"} for k in m}
    log = scan.update_log(log, [{**row, "price": 110.0}], {"A": f(100.0, 110.0), "SPY": f(50.0, 51.0)}, m2)
    assert len(log) == 1 and log[0]["price"] == 100.0
    assert log[0]["ret"] == 0.1 and log[0]["market_ret"] == 0.02


def test_hand_built_scan_end_to_end():
    uni = pd.DataFrame([{"ticker": "A", "fund_name": "A Co", "market": "US"}])
    s = slump(rebound=0.05); s = s * 100 / s.iloc[-1]
    fr = pd.DataFrame({"Close": s, "Adj Close": s, "Stock Splits": 0.0})
    meta = {"A": {"name": "A Co", "sector": "Industrials", "industry": "Tools"}}
    rows = scan.build(uni, {"frames": {"A": fr}, "fx": None}, meta, {"A": {"fetched": END, "currency": "USD", "f": company()}},
                      {"A": "2026-12-30"}, pd.Timestamp(END).date())
    assert rows[0]["rating"] == "Strong" and rows[0]["earnings_soon"] and rows[0]["against"] == []
    rows = scan.build(uni, {"frames": {"A": fr}, "fx": None}, meta, {}, {}, pd.Timestamp(END).date())
    assert rows[0]["rating"] == "Watch"
    note = {"A": {"text": "Split off B", "until": "2027-06-01"}}
    rows = scan.build(uni, {"frames": {"A": fr}, "fx": None}, meta, {"A": {"fetched": END, "currency": "USD", "f": company()}},
                      {}, pd.Timestamp(END).date(), note)
    assert rows[0]["rating"] == "Watch" and "Split off B" in rows[0]["against"]


def test_a_stock_dropped_by_a_passing_error_is_tried_again(monkeypatch):
    import yfinance as yf
    calls = []

    def download(names, **kw):
        calls.append(list(names))
        got = [t for t in names if t != "DE" or len(calls) > 1]
        day = pd.DatetimeIndex(["2026-12-28"])
        return pd.concat({t: pd.DataFrame({"Close": [1.0], "Adj Close": [1.0]}, index=day) for t in got}, axis=1)

    monkeypatch.setattr(yf, "download", download)
    assert set(prices._download(["AAPL", "DE"])) == {"AAPL", "DE"} and calls[1] == ["DE"]
