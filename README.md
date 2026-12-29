# Dip Scanner

Looks through the S&P 500 and TSX 60 after each weekday close for sound
businesses whose shares look temporarily cheap, for holding six months to
several years. Results publish to a dashboard on GitHub Pages.

**Strong means "worth researching", not "buy".** The scanner can't tell you why
a stock fell. Some days nothing is Strong, and that is a normal result.

## How a stock is rated

**1. Is it a real dip?** At least 15% below its 52-week high, *and* further
below than on 80% of days in its own last five years.

**2. Is the business sound?** Four checks:

| Most companies | Banks, insurers and other financials |
|---|---|
| Profitable now and in at least 3 of the last 4 years | Profitable now and every year |
| Reliably brings in cash | Return on equity of 9% or more |
| Debt it can carry | Financial cushion not shrinking |
| Sales and profit holding up | Sales and profit holding up |

Utilities, pipelines, telecoms and real estate trusts get more room on debt and
are judged on operating cash flow.

**3. Is it cheap for that company?** At least 10% below its own usual valuation.

The dashboard also shows whether the price has steadied, but that doesn't affect
the rating. It did at first; it changed the Strong list too much from day to day,
and it did worse than the plain dip rule on past prices.

| Rating | Meaning |
|---|---|
| **Strong** | Passes everything |
| **Watch** | A dip with something missing; the dashboard says what |
| **Avoid** | Losing money, or fails two or more business checks |

Missing data can never earn a Strong. Thresholds live at the top of `dips/rules.py`.

## Does it work?

Nobody knows yet, and the dashboard says so.

- **Track record:** each new dip is logged the day it appears (`docs/log.json`)
  and scored against SPY or XIU from then on.
- **Past prices:** `python backtest.py` tests the price rules only. They did not
  clearly beat owning every stock equally. The business and valuation checks
  can't be tested on free data. Don't tune the rules to make this look better.

## Where the data comes from

- **Stock lists:** daily holdings of the SPY (S&P 500) and XIU (TSX 60) index
  funds. Wikipedia is a cross-check only and can't add or remove a stock.
- **Prices and company figures:** Yahoo Finance, through `yfinance`. Yahoo often
  leaves the newest day out of its daily file, so gaps are filled from the last
  hourly price, which can differ slightly from the official close.
- Only fully closed trading days count, with US and Canadian holidays handled
  separately.

## Schedule

GitHub often starts jobs hours late, so there are four tries after each weekday
close. Once a scan has the newest close for both countries, later tries stop.
To run it yourself: Actions → *Daily dip scan* → *Run workflow*.

## If something looks wrong

- **Yellow warning on the dashboard:** it says what is late or missing.
- **"Data is N days old":** open the Actions tab and read the failed run.
- **The numbers can't be trusted for a stock:** for example, it split off part of
  its business and Yahoo missed it, or it reported problems with its own financial
  controls. Add it to `data/notes.json` and it can't be rated Strong until the
  date you give.

## Files

| Path | What it does |
|---|---|
| `scan.py` | Runs the daily scan |
| `dips/rules.py` | Every rule and threshold |
| `dips/universe.py`, `prices.py`, `fundamentals.py` | Stock lists, prices, company figures |
| `backtest.py` | Tests the price rules on past years; run by hand |
| `docs/index.html` | The dashboard |
| `docs/data.json`, `picks.json`, `log.json`, `backtest.json` | What the dashboard and morning brief read |
| `data/` | Last good stock lists, saved company figures, manual notes |
| `tests/` | Run with `pytest` |

`docs/history/` holds results from the first version of the scanner and is no
longer updated. Some of its US prices are a day old.
