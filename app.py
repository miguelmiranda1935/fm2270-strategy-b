"""Streamlit app for FM 2270 Group BW: a trend-filtered multi-asset portfolio for near-retirees.

Run locally:  streamlit run app.py
All calculations come from strategy.py, which mirrors the group notebook.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import strategy as S

REPO_URL = 'https://github.com/miguelmiranda1935/fm2270-strategy-b'

st.set_page_config(page_title='Trend-filtered portfolio for near-retirees', layout='wide')
st.markdown('<style>section[data-testid="stSidebar"] {width: 380px !important; min-width: 380px !important;}</style>',
            unsafe_allow_html=True)   # a little wider than the default, so labels and dates are not cut off

# Series order, colours (validated categorical slots 1-4) and dash patterns (second cue besides colour)
SERIES = ['Strategy', 'No filter (equal weights)', '60/40', 'S&P 500']
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600']
DASHES = [[1, 0], [2, 3], [7, 3], [1, 0]]
WIDTHS = {'Strategy': 2.5, 'No filter (equal weights)': 1.8, '60/40': 1.8, 'S&P 500': 1.4}

SHORT = {'SPY': 'SPY · US stocks', 'EFA': 'EFA · Intl stocks', 'IEF': 'IEF · Treasuries',
         'GLD': 'GLD · Gold', 'DBC': 'DBC · Commodities', 'VNQ': 'VNQ · US real estate'}
TIMING = ['At the month-end close (same price as the signal)', 'At the close of the next trading day']

DEFAULTS = dict(window=S.WINDOW, sold=100, cost=S.COST * 100, assets=list(S.ASSETS),
                first=pd.Timestamp(S.BT_START).strftime('%b %Y'), last=pd.Timestamp(S.BT_END).strftime('%b %Y'),
                timing=TIMING[0])
CHANGED_LABELS = [('window', 'moving-average window'), ('sold', 'share sold below the average'),
                  ('cost', 'transaction cost'), ('assets', 'ETFs held'), ('first', 'sample start'),
                  ('last', 'sample end'), ('timing', 'when trades are made')]


# ---------------------------------------------------------------- data and calculations
@st.cache_data(show_spinner='Downloading prices from Yahoo Finance and the T-bill rate from FRED...')
def get_data():
    return S.load_data()


@st.cache_data(show_spinner='Running the backtest...')
def compute(assets, window, below, cost, start, end, next_day):
    data = get_data()
    res, R, G, rf, tab = S.backtest(data, assets=list(assets), window=window, below=below, cost=cost,
                                    start=start, end=end, next_day=next_day)
    return res, R, G, rf, tab


try:
    data = get_data()
except Exception as e:
    st.error(f'Could not download the data ({type(e).__name__}). Yahoo Finance sometimes limits requests: '
             'wait a minute and try again.')
    if st.button('Try again'):
        st.cache_data.clear()
        st.rerun()
    st.stop()

px_d, px_m, rets_m, rf_m, rets_exec = data
months = {d.strftime('%b %Y'): d for d in px_m.loc[S.BT_START:S.BT_END].index}   # label -> month-end


# ---------------------------------------------------------------- sidebar
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v

with st.sidebar:
    st.header('Change an assumption')
    st.caption('Change the main assumptions of the strategy and see how the results respond. Under each option you '
               'can see the setting used in our prospectus; "Reset to prospectus settings" brings them all back.')

    with st.container(border=True):
        st.markdown('**The trend rule**')
        window = st.slider('Moving-average window (months)', 3, 24, key='window',
                           help='Each month, an ETF stays in the portfolio only if its price is above its average '
                                'over the last N month-ends.')
        st.caption(f'Prospectus: {DEFAULTS["window"]} months')
        sold = st.select_slider('Share of the stake sold when the price falls below its average',
                                [0, 25, 50, 75, 100], key='sold', format_func=lambda x: f'{x}%',
                                help='When an ETF\'s price falls below its moving average, we sell this share of our '
                                     'stake in it and put the money in 3-month T-bills. 0% means never selling, '
                                     'which is the same as having no filter.')
        st.caption('Prospectus: 100% (the whole stake moves to T-bills)')

    with st.container(border=True):
        st.markdown('**ETFs held**')
        st.caption('The money is split equally between the ETFs selected (5 ETFs = 20% each, 4 = 25%, ...).')
        assets = st.multiselect('ETFs held', S.ALL_ASSETS, key='assets', format_func=lambda a: SHORT[a],
                                label_visibility='collapsed')
        st.caption('Prospectus: SPY, EFA, IEF, GLD and DBC, 20% each.')
        st.caption('VNQ (US real estate) is not in our portfolio. It is the fifth asset in Faber (2007), which we '
                   'replaced with gold: add VNQ and remove GLD to compare the two versions.')

    with st.container(border=True):
        st.markdown('**Costs and trading**')
        cost = st.slider('Transaction cost (% of value traded)', 0.0, 1.0, step=0.05, key='cost', format='%.2f%%',
                         help='Paid on every purchase or sale: when a signal changes, and when the portfolio is '
                              'brought back to equal weights each month.')
        st.caption('Prospectus: 0.10%')
        timing = st.radio('When trades are made', TIMING, key='timing',
                          help='The signal uses each month\'s closing price. The first option assumes we can trade at '
                               'that same price; the second waits one day after seeing the signal, which is more '
                               'realistic. The 60/40 and the S&P 500 use the same timing.')
        st.caption('Prospectus: at the month-end close')

    with st.container(border=True):
        st.markdown('**Sample period**')
        c_a, c_b = st.columns(2)
        first = c_a.selectbox('Start', list(months), key='first')
        last = c_b.selectbox('End', list(months), key='last')
        st.caption(f'Prospectus: {DEFAULTS["first"]} to {DEFAULTS["last"]}')

    st.button('Reset to prospectus settings', width='stretch', on_click=reset)

if not assets:
    st.warning('Pick at least one asset in the sidebar.')
    st.stop()

next_day = timing == TIMING[1]
start, end = months[first], months[last]
full_end = end
end = min(end, pd.Timestamp(S.EX_END)) if next_day else end
earliest = S.first_valid_start(px_m, assets, window)
notes = []
if start < earliest:
    notes.append(f'The sample starts in {earliest:%b %Y}, the first month with a {window}-month average '
                 f'for every asset.')
    start = earliest
if next_day and full_end > end:
    notes.append('With next-day trading the sample ends in September 2026: October needs the first November price.')
if len(px_m.loc[start:end]) < 36:
    st.warning('Choose a sample of at least 3 years.')
    st.stop()

res, R, G, rf, tab = compute(tuple(assets), window, (100 - sold) / 100, cost / 100,
                             str(start.date()), str(end.date()), next_day)
is_default = all(st.session_state[k] == v for k, v in DEFAULTS.items())


# ---------------------------------------------------------------- header
st.title('A trend-filtered multi-asset portfolio for near-retirees')
st.markdown(
    'Our strategy holds five ETFs at equal weight (US equities, international equities, US Treasuries, gold, '
    'commodities). At each month-end, an ETF stays invested only if its price is above its moving average; '
    'otherwise that slice earns the 3-month T-bill. Built for **US near-retirees** who care most about avoiding '
    'a large loss. Adapted from Faber (2007). For comparison, the sidebar also lets you add US real estate (VNQ).')

if is_default:
    st.caption('Default settings = the prospectus. Change any assumption in the sidebar to see its effect.')
else:
    changed = [label for k, label in CHANGED_LABELS if st.session_state[k] != DEFAULTS[k]]
    st.info('You changed: ' + ', '.join(changed) + '. Numbers differ from the prospectus. '
            'Use "Reset to prospectus settings" in the sidebar to go back.')
for n in notes:
    st.caption(n)

st.caption(f'{R.index[0]:%b %Y} to {R.index[-1]:%b %Y} ({len(R)} months), monthly, net of {cost:.2f}% costs, '
           'US dollars. Benchmark: 60% SPY / 40% IEF, rebalanced monthly.')

# ---------------------------------------------------------------- headline numbers
st_, bm = tab['Strategy'], tab['60/40']
c1, c2, c3, c4 = st.columns(4)
c1.metric('Annualised return (CAGR)', f"{st_['Annualised return, CAGR (geometric)']:.2%}",
          f"{100 * (st_['Annualised return, CAGR (geometric)'] - bm['Annualised return, CAGR (geometric)']):+.2f} p.p. vs 60/40")
c2.metric('Volatility', f"{st_['Annualised volatility']:.2%}",
          f"{100 * (st_['Annualised volatility'] - bm['Annualised volatility']):+.2f} p.p. vs 60/40", delta_color='inverse')
c3.metric('Sharpe ratio', f"{st_['Sharpe ratio']:.2f}",
          f"{st_['Sharpe ratio'] - bm['Sharpe ratio']:+.2f} vs 60/40")
c4.metric('Worst loss (maximum drawdown)', f"{st_['Maximum drawdown']:.2%}",
          f"{100 * (st_['Maximum drawdown'] - bm['Maximum drawdown']):+.2f} p.p. vs 60/40")


# ---------------------------------------------------------------- charts
def line_chart(wide, title, y_title, log=False, fmt='.2f'):
    """Altair line chart with one colour + dash per series and a hover crosshair showing all values."""
    df = wide.reset_index(names='Date').melt('Date', var_name='Portfolio', value_name='Value')
    order = [s for s in SERIES if s in wide.columns]
    pick = lambda values: [values[SERIES.index(s)] for s in order]   # each series keeps its own colour and dash
    color = alt.Color('Portfolio:N', scale=alt.Scale(domain=order, range=pick(COLORS)), sort=order,
                      legend=alt.Legend(orient='top', title=None, symbolType='stroke', symbolStrokeWidth=3))
    dash = alt.StrokeDash('Portfolio:N', scale=alt.Scale(domain=order, range=pick(DASHES)), legend=None)
    width = alt.StrokeWidth('Portfolio:N', scale=alt.Scale(domain=order, range=[WIDTHS[s] for s in order]),
                            legend=None)
    y = alt.Y('Value:Q', title=y_title, scale=alt.Scale(type='log') if log else alt.Scale(),
              axis=alt.Axis(format=fmt, grid=True, gridOpacity=0.4))
    x = alt.X('Date:T', title=None, axis=alt.Axis(grid=False))
    base = alt.Chart(df).encode(x=x)
    lines = base.mark_line().encode(y=y, color=color, strokeDash=dash, strokeWidth=width)
    hover = alt.selection_point(fields=['Date'], nearest=True, on='pointerover', empty=False, clear='pointerout')
    tooltip = [alt.Tooltip('Date:T', format='%b %Y')] + [alt.Tooltip(f'{s}:Q', format=fmt) for s in order]
    rule = (base.transform_pivot('Portfolio', value='Value', groupby=['Date'])
            .mark_rule(color='#888888', strokeWidth=1)
            .encode(opacity=alt.condition(hover, alt.value(0.8), alt.value(0)), tooltip=tooltip)
            .add_params(hover))
    points = lines.mark_point(filled=True, size=50, shape='circle').encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    return (lines + rule + points).properties(title=title, height=380)


def fmt(v, kind):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '—'
    return {'pct': f'{v:.2%}', 'pct0': f'{v:.0%}', 'num': f'{v:.2f}', 'int': f'{v:.0f}'}[kind]


tab_perf, tab_crisis, tab_about = st.tabs(['Performance', 'Large falls', 'Method'])

with tab_perf:
    # each button in the colour of its line: filled when shown, outlined when hidden
    text_on = ['#ffffff', '#ffffff', '#10201c', '#2a1e00']   # readable text on each fill colour
    st.markdown('<style>' + ''.join(
        f'.st-key-shown button[data-variant="pills"]:nth-of-type({i + 1}) {{border: 2px solid {c} !important;}}'
        f'.st-key-shown button[data-variant="pills"]:nth-of-type({i + 1})[aria-pressed="true"] '
        f'{{background: {c} !important;}}'
        f'.st-key-shown button[data-variant="pills"]:nth-of-type({i + 1})[aria-pressed="true"] p {{color: {t} !important;}}'
        f'.st-key-shown button[data-variant="pills"]:nth-of-type({i + 1})[aria-pressed="false"] '
        f'{{background: transparent !important;}}'
        f'.st-key-shown button[data-variant="pills"]:nth-of-type({i + 1})[aria-pressed="false"] p '
        f'{{color: {c} !important; opacity: 0.75;}}'
        for i, (c, t) in enumerate(zip(COLORS, text_on))) + '</style>', unsafe_allow_html=True)
    shown = st.pills('Show in the charts', SERIES, selection_mode='multi', default=SERIES, key='shown',
                     help='Click a portfolio to hide it from both charts; click again to show it.')
    W = pd.DataFrame({k: S.wealth(R[k]) for k in R})
    if shown:
        W_shown = W[[s for s in SERIES if s in shown]]
        st.altair_chart(line_chart(W_shown, 'Growth of 1 dollar invested, net of costs (log scale, all start at 1)',
                                   'Value of 1 dollar', log=True), width='stretch')
        DD = W_shown / W_shown.cummax() - 1
        st.altair_chart(line_chart(DD, 'Drawdown: loss from the previous peak', 'Loss from peak', fmt='.0%'),
                        width='stretch')
    else:
        st.info('Pick at least one portfolio above to see the charts.')

    # main measures: the best of the four portfolios in each row is shaded green
    st.subheader('Main performance measures')
    main = [('Annualised return, CAGR (geometric)', 'Annualised return (CAGR)', 'pct', 1),
            ('Annualised volatility', 'Volatility', 'pct', -1),
            ('Sharpe ratio', 'Sharpe ratio', 'num', 1),
            ('Maximum drawdown', 'Worst loss (maximum drawdown)', 'pct', 1),
            ('Longest drawdown (months below a peak)', 'Longest time below a previous peak (months)', 'int', -1),
            ('Alpha vs 60/40 (annualised)', 'Alpha vs 60/40 (annualised)', 'pct', 1)]
    M = tab.loc[[k for k, _, _, _ in main], list(R.columns)].astype(float)
    M.loc['Alpha vs 60/40 (annualised)', '60/40'] = np.nan
    M.index = [label for _, label, _, _ in main]

    def best(row):
        better = M.loc[row.name] * next(d for _, label, _, d in main if label == row.name)
        return ['background-color: rgba(0, 184, 148, 0.30); font-weight: 600' if v == better.max() else ''
                for v in better]

    kinds = {label: kind for _, label, kind, _ in main}
    D = M.apply(lambda row: row.map(lambda v: fmt(v, kinds[row.name])), axis=1)
    sty = D.style.apply(best, axis=1)
    st.dataframe(sty, width='stretch')
    st.caption('Green: the best of the four portfolios on each measure. CAGR is the return an investor actually '
               'earns. Sharpe ratio uses the 3-month T-bill. Alpha comes from a regression of monthly excess returns '
               'on the 60/40\'s excess returns, annualised (× 12).')

    with st.expander('More measures'):
        rows = [('Annualised return, mean x 12 (course measure)', 'Annualised return, mean × 12 (arithmetic)', 'pct'),
                ('Beta vs 60/40 (not annualised)', 'Beta vs 60/40 (not annualised)', 'num'),
                ('Alpha t-stat (OLS)', 'Alpha t-stat, OLS', 'num'),
                ('Alpha t-stat (Newey-West, 6 lags)', 'Alpha t-stat, Newey-West (6 lags)', 'num'),
                ('Information ratio vs 60/40 (formula sheet: active / tracking error)',
                 'Information ratio vs 60/40 (formula sheet)', 'num'),
                ('Information ratio, regression version (alpha / sigma(eps))', 'Information ratio, regression (α ÷ σ(ε))', 'num'),
                ('Tracking error vs 60/40 (annualised)', 'Tracking error vs 60/40', 'pct'),
                ('Average drawdown', 'Average drawdown', 'pct'),
                ('Gross CAGR (before costs)', 'CAGR before costs', 'pct'),
                ('Annual turnover', 'Annual turnover', 'pct0'),
                ('Share of time invested', 'Share of time invested', 'pct0')]
        relative = {'Beta vs 60/40 (not annualised)', 'Alpha t-stat (OLS)', 'Alpha t-stat (Newey-West, 6 lags)',
                    'Information ratio vs 60/40 (formula sheet: active / tracking error)',
                    'Information ratio, regression version (alpha / sigma(eps))', 'Tracking error vs 60/40 (annualised)'}
        show = pd.DataFrame({col: [('—' if (col == '60/40' and key in relative) else fmt(tab.loc[key, col], kind))
                                   for key, _, kind in rows] for col in R.columns},
                            index=[label for _, label, _ in rows])
        st.dataframe(show, width='stretch', height=(len(rows) + 1) * 35 + 3)
        st.caption('Mean × 12 is the arithmetic average return. Beta is not annualised. |t| > 1.96 means '
                   'significant at 5%.')

EPISODE_NAMES = {2009: 'Global financial crisis', 2020: 'Covid', 2022: 'Inflation shock'}   # by trough year

with tab_crisis:
    cr = S.crisis_table(R)
    if cr.empty:
        st.subheader('Large S&P 500 falls')
        st.write('No S&P 500 fall of 15% or more in the chosen period.')
    else:
        lows = [pd.Timestamp(e.split(' to ')[1]) for e in cr.iloc[:, 0]]
        n = len(cr)
        st.subheader('How each portfolio did in the biggest S&P 500 fall' if n == 1 else
                     f'How each portfolio did in the {["two", "three", "four", "five"][n - 2] if n <= 5 else n} '
                     'biggest S&P 500 falls')
        T = cr.set_index(cr.columns[0]).map(lambda v: f'{v:.1%}')
        T.index = [f'{EPISODE_NAMES[d.year]}, {e}' if d.year in EPISODE_NAMES else e for d, e in zip(lows, T.index)]
        rec = S.recovery_table(R)
        T.loc['Months to recover the peak value (same order as above)'] = \
            [' / '.join(str(v) for v in rec[c]) for c in T.columns]
        T.index.name = 'Episode'
        st.dataframe(T, width='stretch')
        st.caption('Every fall of the S&P 500 of 15% or more from a previous month-end peak. Each row shows the '
                   'return of each portfolio from the month-end when the S&P 500 peaked to the month-end when it hit '
                   'bottom; the last row, the months each portfolio took to get back to its value at that peak '
                   '(0 if it never fell below it).')

    st.subheader('Return in each calendar year: strategy vs 60/40')
    Y = R.groupby(R.index.year).apply(lambda x: (1 + x).prod() - 1)
    df = Y[['Strategy', '60/40']].reset_index(names='Year').melt('Year', var_name='Portfolio', value_name='Return')
    bars = alt.Chart(df).mark_bar().encode(
        x=alt.X('Year:O', title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset('Portfolio:N', sort=['Strategy', '60/40']),
        y=alt.Y('Return:Q', title='Return in the year', axis=alt.Axis(format='.0%', gridOpacity=0.4)),
        color=alt.Color('Portfolio:N', scale=alt.Scale(domain=['Strategy', '60/40'], range=[COLORS[0], COLORS[2]]),
                        legend=alt.Legend(orient='top', title=None)),
        tooltip=[alt.Tooltip('Year:O'), alt.Tooltip('Portfolio:N'), alt.Tooltip('Return:Q', format='.1%')])
    zero = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color='#888888').encode(y='y:Q')
    st.altair_chart((bars + zero).properties(height=340), width='stretch')
    gap = (Y['Strategy'] - Y['60/40']).sort_values()
    beat = int((gap > 0).sum())
    ahead = ', '.join(f'{y} ({100 * v:+.0f} p.p.)' for y, v in gap[gap > 0].iloc[::-1].head(2).items())
    behind = ', '.join(f'{y} ({100 * v:+.0f} p.p.)' for y, v in gap[gap < 0].head(2).items())
    st.caption(f'The strategy beat the 60/40 in {beat} of {len(Y)} calendar years. Biggest leads: {ahead or "none"}. '
               f'Biggest lags: {behind or "none"}. First and last years may be partial.')

with tab_about:
    st.markdown(f"""
**Data.** Daily dividend-adjusted closes from Yahoo Finance (`yfinance`), last trading day of each month; the
3-month T-bill rate from FRED (TB3MS). Month *t* earns the T-bill rate known at the end of *t−1*. Simple returns.

**Rule.** At the end of month *t*, each ETF is compared with the average of its last *N* month-end prices. Above:
the slice is held in month *t+1*. Below: it earns the T-bill. Every month the portfolio goes back to equal
weights. Costs are charged on the share of the portfolio traded (signal changes and rebalancing).

**Benchmarks.** The 60/40 (60% SPY, 40% IEF, rebalanced monthly) is the main benchmark, used for alpha, beta and
the information ratio. The S&P 500 (SPY) and the same ETFs without the filter are shown for comparison.

**Limits.** Past results do not guarantee future ones. The prospectus sample contains only three large falls, a monthly
signal cannot react to a crash inside a month (2020), and the assets were chosen today. See the prospectus for
the full discussion.

**Code.** The calculations in this app are the same functions as in our Colab notebook. Source code:
{REPO_URL}. The app was built with AI coding assistance (Claude) and checked against the notebook.

*Educational project for FM 2270 Financial Modeling, Nova SBE. Not investment advice.*
""")
