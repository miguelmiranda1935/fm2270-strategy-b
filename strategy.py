"""Trend-filtered multi-asset portfolio for near-retirees (adapted from Faber, 2007).

Calculation code shared by the Streamlit app. The functions below are copied from the
group notebook (FM_BW_notebook_final.ipynb, sections 1-7) with one change only:
data and parameters are passed as arguments instead of notebook globals. With the default
settings the app therefore reproduces the notebook's numbers.
"""
import time

import numpy as np
import pandas as pd

# ----- Defaults: identical to Section 1 of the notebook -----
ASSETS = ['SPY', 'EFA', 'IEF', 'GLD', 'DBC']
EXTRA = ['VNQ']        # optional in the app only: US real estate (REITs), Faber's (2007) fifth asset, replaced by gold
ALL_ASSETS = ASSETS + EXTRA
ASSET_NAMES = {'SPY': 'US equities (SPY)', 'EFA': 'International equities (EFA)',
               'IEF': 'US Treasuries 7-10y (IEF)', 'GLD': 'Gold (GLD)', 'DBC': 'Commodities (DBC)',
               'VNQ': 'US real estate (VNQ)'}
WINDOW = 8             # months in the moving average (Faber, 2007, uses 10; see notebook Section 9)
COST = 0.001           # 0.10% of the value traded
BELOW = 0.0            # share of a slice kept invested when below its average (0 = all to T-bills)
DL_START = '2006-01-01'
DL_END = '2026-11-01'  # exclusive -> last day used is 31 Oct 2026
BT_START = '2007-01-31'
BT_END = '2026-10-31'
EX_END = '2026-09-30'  # next-day execution test ends one month earlier (needs the first November price)
CRASH = -0.15          # an S&P 500 fall of 15% or more counts as a crisis episode
FRED_URL = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=TB3MS'


# ----- Data (Section 2) -----
def _retry(fn, tries=4, wait=3):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # network hiccups and Yahoo rate limits
            last = e
            time.sleep(wait * (i + 1))
    raise last


def load_data():
    """Daily adjusted prices (Yahoo Finance) and the 3-month T-bill (FRED), as in the notebook."""
    import yfinance as yf

    def _yahoo():
        d = yf.download(ALL_ASSETS, start=DL_START, end=DL_END, auto_adjust=True, progress=False)['Close'][ALL_ASSETS]
        if d.dropna(how='all').empty:
            raise RuntimeError('Yahoo Finance returned no data')
        return d

    px_d = _retry(_yahoo)
    if px_d.index.tz is not None:
        px_d.index = px_d.index.tz_localize(None)

    tb = _retry(lambda: pd.read_csv(FRED_URL, index_col=0, parse_dates=True).iloc[:, 0])
    tb = pd.to_numeric(tb, errors='coerce')
    return prepare(px_d, tb)


def prepare(px_d, tb):
    """Month-end prices, simple returns and the monthly T-bill return (notebook Section 2)."""
    px_m = px_d.resample('ME').last()                 # last trading day of each month
    rets_m = px_m.pct_change()                        # simple monthly returns
    tb = tb.copy()
    tb.index = tb.index + pd.offsets.MonthEnd(0)      # label each month by its last day
    rf_m = (tb / 100 / 12).shift(1).reindex(px_m.index)   # month t earns the rate of month t-1
    px_first = px_d.resample('ME').first()            # first trading-day close of each month
    rets_exec = px_first.pct_change().shift(-1)       # next-day execution returns (Section 9)
    return px_d, px_m, rets_m, rf_m, rets_exec


# ----- Backtest engine (Section 4) -----
def run(px_m, rets_m, rf_m, assets, weights, use_filter=True, window=WINDOW, below=0.0, cost=COST,
        lag=1, start=BT_START, end=BT_END, rets=None):
    """Monthly backtest. below = share of a slice kept invested when the price is under its average
    (0 = all to T-bills, our rule). lag=0 is ONLY a look-ahead diagnostic."""
    p, r = px_m[assets], (rets_m if rets is None else rets)[assets]
    w_target = pd.Series(weights, index=assets)
    if use_filter:
        sma_ = p.rolling(window).mean()
        sig = (p > sma_).astype(float).where(sma_.notna())
        pos = (sig + (1 - sig) * below).shift(lag)
    else:
        pos = pd.DataFrame(1.0, index=p.index, columns=assets)
    idx = r.loc[start:end].index
    W = pos.loc[idx] * w_target                      # weights in ETFs; 1 - sum(W) is in T-bills
    if W.isna().any().any() or r.loc[idx].isna().any().any() or rf_m.loc[idx].isna().any():
        raise ValueError('Missing data or signals in the backtest period')
    rows, w_prev = [], pd.Series(0.0, index=assets)  # start fully in cash: the first month pays entry costs
    for t in idx:
        w_t = W.loc[t]
        traded = (w_t - w_prev).abs().sum()          # share of the portfolio bought or sold
        gross = (w_t * r.loc[t]).sum() + (1 - w_t.sum()) * rf_m.loc[t]
        rows.append((t, gross, gross - cost * traded, traded, w_t.sum()))
        w_prev = w_t * (1 + r.loc[t]) / (1 + gross)  # weights at month-end, after drifting
    return pd.DataFrame(rows, columns=['date', 'gross', 'net', 'traded', 'invested']).set_index('date')


def first_valid_start(px_m, assets, window, lag=1):
    """Earliest month with a moving average for every selected asset (after the lag)."""
    sma = px_m[assets].rolling(window).mean()
    ok = sma.notna().all(axis=1).shift(lag, fill_value=False)
    return ok[ok].index[0]


# ----- Performance measures (Section 5) -----
def wealth(r):
    """Value of 1 invested, starting at exactly 1 at the end of the month before the first return."""
    w = (1 + r).cumprod()
    return pd.concat([pd.Series(1.0, index=[w.index[0] - pd.offsets.MonthEnd(1)]), w])


def max_dd(r):
    w = wealth(r)
    return (w / w.cummax() - 1).min()


def cagr(r):
    return (1 + r).prod() ** (12 / len(r)) - 1


def drawdown_stats(r):
    """Maximum drawdown, average drawdown (mean depth of each episode) and longest drawdown in months."""
    w = wealth(r)
    dd = w / w.cummax() - 1
    depths, n, longest, low = [], 0, 0, 0.0
    for x in dd:
        if x < -1e-12:
            n, low = n + 1, min(low, x)
        else:
            if n > 0:
                depths.append(low)
            n, low = 0, 0.0
        longest = max(longest, n)
    if n > 0:
        depths.append(low)
    return dd.min(), (np.mean(depths) if depths else 0.0), longest


def metrics(r, bench, rf, sp):
    """The notebook's performance table for one portfolio. bench = 60/40, sp = S&P 500 (net returns)."""
    import statsmodels.api as sm
    ex, exb = r - rf.loc[r.index], bench - rf.loc[r.index]
    beta = ex.cov(exb) / exb.var()
    alpha_m = ex.mean() - beta * exb.mean()
    resid = ex - alpha_m - beta * exb
    active = r - bench
    if resid.std() > 1e-12:
        X = sm.add_constant(exb.values)
        ols = sm.OLS(ex.values, X).fit()
        nw = sm.OLS(ex.values, X).fit(cov_type='HAC', cov_kwds={'maxlags': 6})
        t_ols, p_ols, t_nw, p_nw = ols.tvalues[0], ols.pvalues[0], nw.tvalues[0], nw.pvalues[0]
    else:
        t_ols = p_ols = t_nw = p_nw = np.nan
    mdd, avg_dd, longest = drawdown_stats(r)
    return {'Annualised return, mean x 12 (course measure)': 12 * r.mean(),
            'Annualised return, CAGR (geometric)': cagr(r),
            'Annualised volatility': np.sqrt(12) * r.std(),
            'Sharpe ratio': np.sqrt(12) * ex.mean() / ex.std(),
            'Beta vs 60/40 (not annualised)': beta,
            'Alpha vs 60/40 (annualised)': 12 * alpha_m,
            'Alpha t-stat (OLS)': t_ols,
            'Alpha p-value (OLS)': p_ols,
            'Alpha t-stat (Newey-West, 6 lags)': t_nw,
            'Alpha p-value (Newey-West)': p_nw,
            'Information ratio vs 60/40 (formula sheet: active / tracking error)':
                np.sqrt(12) * active.mean() / active.std() if active.std() > 0 else np.nan,
            'Tracking error vs 60/40 (annualised)': np.sqrt(12) * active.std(),
            'Information ratio, regression version (alpha / sigma(eps))':
                12 * alpha_m / (np.sqrt(12) * resid.std()) if resid.std() > 1e-12 else np.nan,
            'Residual volatility sigma(eps) (annualised)': np.sqrt(12) * resid.std(),
            'Maximum drawdown': mdd,
            'Average drawdown': avg_dd,
            'Longest drawdown (months below a peak)': longest,
            'Beta vs S&P 500': ex.cov(sp - rf.loc[r.index]) / (sp - rf.loc[r.index]).var()}


# ----- Crisis episodes (Section 7) -----
def episodes(w, thr=CRASH):
    """Falls of at least |thr| from the previous peak: (peak date, trough date, recovery date, fall)."""
    eps, peak, peak_d, low, low_d = [], w.iloc[0], w.index[0], 0.0, None
    for d, v in w.items():
        if v >= peak:
            if low <= thr:
                eps.append((peak_d, low_d, d, low))
            peak, peak_d, low, low_d = v, d, 0.0, None
        elif v / peak - 1 < low:
            low, low_d = v / peak - 1, d
    if low <= thr:
        eps.append((peak_d, low_d, None, low))
    return eps


# ----- One call for the app -----
def backtest(data, assets=ASSETS, window=WINDOW, below=BELOW, cost=COST, start=BT_START, end=BT_END,
             next_day=False):
    """Strategy, no-filter version, 60/40 and S&P 500 with the chosen settings.
    Returns (res, R, G, rf, tab): per-portfolio run tables, net and gross returns, T-bill, metrics table."""
    px_d, px_m, rets_m, rf_m, rets_exec = data
    rets = rets_exec if next_day else None
    weights = [1 / len(assets)] * len(assets)
    kw = dict(cost=cost, start=start, end=end, rets=rets)
    res = {'Strategy': run(px_m, rets_m, rf_m, assets, weights, window=window, below=below, **kw),
           'No filter (equal weights)': run(px_m, rets_m, rf_m, assets, weights, use_filter=False, **kw),
           '60/40': run(px_m, rets_m, rf_m, ['SPY', 'IEF'], [0.6, 0.4], use_filter=False, **kw),
           'S&P 500': run(px_m, rets_m, rf_m, ['SPY'], [1.0], use_filter=False, **kw)}
    R = pd.DataFrame({k: v['net'] for k, v in res.items()})
    G = pd.DataFrame({k: v['gross'] for k, v in res.items()})
    rf = rf_m.loc[R.index]
    tab = pd.DataFrame({k: metrics(R[k], R['60/40'], rf, R['S&P 500']) for k in R})
    tab.loc['Gross CAGR (before costs)'] = [cagr(G[k]) for k in R]
    tab.loc['Annual turnover'] = [res[k]['traded'].mean() * 12 for k in R]
    tab.loc['Share of time invested'] = [res[k]['invested'].mean() for k in R]
    return res, R, G, rf, tab


def crisis_table(R):
    """Loss from S&P 500 peak to trough for every portfolio, for each S&P fall of 15% or more."""
    W_all = {k: wealth(R[k]) for k in R}
    rows = []
    for peak_d, low_d, rec_d, dd in episodes(W_all['S&P 500']):
        row = {'Episode (S&P peak to trough)': f'{peak_d:%b %Y} to {low_d:%b %Y}'}
        for name, w in W_all.items():
            row[name] = w[low_d] / w[peak_d] - 1
        rows.append(row)
    return pd.DataFrame(rows)


def months_to_recover(w, start, end):
    """Months from `start` until the portfolio is back at its value at `start`, counted after its
    lowest point between `start` and `end` (when the S&P recovers). 0 if it never fell below."""
    seg = w.loc[start:]
    low_d = w.loc[start:end].idxmin()
    if w[low_d] >= w[start]:
        return 0
    back = seg.loc[low_d:]
    back = back[back >= w[start]]
    return seg.index.get_loc(back.index[0]) if not back.empty else 'not yet'


def recovery_table(R):
    """For each S&P fall of 15% or more: months each portfolio took to get back to its value at the S&P peak."""
    W_all = {k: wealth(R[k]) for k in R}
    last = W_all['S&P 500'].index[-1]
    return pd.DataFrame([{name: months_to_recover(w, peak_d, rec_d if rec_d is not None else last)
                          for name, w in W_all.items()}
                         for peak_d, low_d, rec_d, dd in episodes(W_all['S&P 500'])])
