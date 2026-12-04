# A trend-filtered multi-asset portfolio for near-retirees

Streamlit app for the FM 2270 Financial Modeling group project (Nova SBE), **Group BW**:
Francisco Pinto, Henrique Cortes, Marta Gama, José Albino, Miguel Miranda.

**Live app:** https://fm2270-strategy-b.streamlit.app

## What it does

The strategy holds five ETFs at equal weight: US equities (SPY), international equities (EFA),
7–10 year US Treasuries (IEF), gold (GLD) and commodities (DBC). At each month-end, an ETF stays
invested only if its price is above its 8-month moving average; otherwise that slice earns the
3-month T-bill (adapted from Faber, 2007, who uses a 10-month average). The target client is a US near-retiree who cares most
about avoiding a large loss.

The user can change one assumption at a time and see the effect on performance against the
benchmark (60% SPY / 40% IEF, rebalanced monthly), the S&P 500 and the same ETFs without the filter:

- moving-average window (3–24 months)
- share of the stake sold when the price falls below its average
- transaction cost
- which ETFs are held (VNQ, US real estate, can be added for comparison)
- sample start and end
- trading at the month-end close or at the next trading day's close

The app shows the growth of 1 dollar and the drawdowns (each portfolio can be shown or hidden), the main
performance measures and a fuller table (alpha, beta, information ratio, turnover...), the loss and recovery
time of each portfolio in every S&P 500 fall of 15% or more, and returns by calendar year.

## Consistency with the notebook

`strategy.py` contains the same functions as the group notebook (`FM_BW_notebook_final.ipynb`):
data download, signal, backtest engine, performance measures and crisis episodes. Only the way data and
parameters are passed changed (arguments instead of notebook globals). With the default settings the app
shows the prospectus numbers: strategy CAGR 6.95%, Sharpe ratio 0.86, maximum drawdown −9.83%
(January 2007 – October 2026, net of 0.10% costs). The green banner at the top says when the settings
are the prospectus settings.

## Data

- Prices: Yahoo Finance via `yfinance`, daily dividend-adjusted closes, last trading day of each month.
- Risk-free rate: FRED, 3-Month Treasury Bill (TB3MS), read as CSV (no API key needed).
- Download window fixed in the code (January 2006 – October 2026), so results do not move over time.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.10 or later.

## Files

| File | Content |
|---|---|
| `app.py` | Interface: sidebar settings, charts, tables |
| `strategy.py` | All calculations (same functions as the notebook) |
| `requirements.txt` | Python packages |

## Generative-AI disclosure

AI (Claude) was used as an assistant: the team defined a north start and wrote an initial code. Then,
AI coding assistance was used to correct errors, polish the code and go back-and-forth with the team
in important decisions and helped write the text sections.The group checked the code and confirmed that, with default settings, the app
reproduces the notebook's numbers.
