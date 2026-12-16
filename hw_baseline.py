"""
Hull & White (2017) "Optimal delta hedging for options" -- baseline regression.

Eq. (6):  (df - d_BS*dS)/S = (vega_BS/S)/sqrt(T) * (dS/S) * (a + b*d_BS + c*d_BS^2) + eps
          estimated by OLS without intercept, separately for calls and puts.
MV delta: d_MV = d_BS + vega_BS * A_d,  A_d = (a + b*d + c*d^2) / (S*sqrt(T))
Gain    : 1 - SSE(df - d_MV*dS) / SSE(df - d_BS*dS)

Protocol (professor's brief): DTE > 14, 0.05 <= |delta| <= 0.95, 36-month rolling
training window, test on the following month, 84 test months, no look-ahead
(training pairs whose t+1 day falls in the test month are dropped).

Usage: python hw_baseline.py <path_to_parquet> [out_dir] [--own-delta]
"""
import sys, os
import numpy as np, pandas as pd
from scipy.stats import norm

Q_DIV = 0.02          # SPY dividend yield assumption for BS vega (best match to vendor DELTA)
TRAIN_M, MAX_TEST = 36, 84

def load_pairs(path, own_delta=False):
    df = pd.read_parquet(path)
    df['QUOTE_DATE'] = pd.to_datetime(df['QUOTE_DATE'])
    df['oid'] = df['option_id'].astype(str)
    df['cp'] = df['oid'].str[0]
    # risk-free: 1Y_US in %, missing on bond-market holidays -> forward fill by date
    rate = df.groupby('QUOTE_DATE')['1Y_US'].first().sort_index().ffill().bfill() / 100
    df['r'] = df['QUOTE_DATE'].map(rate)
    S, K, sig, T = df.UNDERLYING_LAST, df.STRIKE, df.IV, df.DTE / 365.0
    d1 = (np.log(S / K) + (df.r - Q_DIV + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
    df['T'] = T
    df['VEGA'] = S * np.exp(-Q_DIV * T) * norm.pdf(d1) * np.sqrt(T)   # per 1.00 of vol
    if own_delta:
        dc = np.exp(-Q_DIV * T) * norm.cdf(d1)
        df['DELTA'] = np.where(df.cp == 'C', dc, dc - np.exp(-Q_DIV * T))
    # one-day pairs (t, t+1) on the global trading calendar, same contract
    dates = np.sort(df.QUOTE_DATE.unique())
    df['di'] = df.QUOTE_DATE.map({d: i for i, d in enumerate(dates)})
    df = df.sort_values(['oid', 'di'])
    g = df.groupby('oid', sort=False)
    df['di1'] = g.di.shift(-1); df['MID1'] = g.MID.shift(-1)
    df['S1'] = g.UNDERLYING_LAST.shift(-1); df['DATE1'] = g.QUOTE_DATE.shift(-1)
    p = df[df.di1 == df.di + 1].copy()
    # filters, applied at the hedge date t
    p = p[(p.DTE > 14) & (p.DELTA.abs() >= 0.05) & (p.DELTA.abs() <= 0.95)]
    S = p.UNDERLYING_LAST
    p['dS_n'] = (p.S1 - S) / S                      # normalised: S_t = 1
    p['df_n'] = (p.MID1 - p.MID) / S
    p['eps_bs'] = p.df_n - p.DELTA * p.dS_n
    base = (p.VEGA / S) / np.sqrt(p['T']) * p.dS_n
    p['x0'], p['x1'], p['x2'] = base, base * p.DELTA, base * p.DELTA**2
    p['YM'] = p.QUOTE_DATE.dt.to_period('M')
    p['YM1'] = p.DATE1.dt.to_period('M')
    return p

def ols(X, y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    n, k = X.shape
    s2 = res @ res / (n - k)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r2 = 1 - res @ res / (y @ y)                     # uncentred, no intercept
    return coef, se, r2

def run(p):
    X = ['x0', 'x1', 'x2']
    months = sorted(p.YM.unique())
    coefs, test_rows = [], []
    for i in range(TRAIN_M, min(len(months), TRAIN_M + MAX_TEST)):
        m = months[i]; win = months[i - TRAIN_M:i]
        tr = p[p.YM.isin(win) & (p.YM1 < m)]         # no pair may end inside the test month
        te = p[p.YM == m]
        for cp in ['C', 'P']:
            a = tr[tr.cp == cp]; b = te[te.cp == cp].copy()
            c, se, r2 = ols(a[X].values, a.eps_bs.values)
            coefs.append(dict(test_month=str(m), cp=cp, n_train=len(a), a=c[0], b=c[1], c=c[2],
                              se_a=se[0], se_b=se[1], se_c=se[2], r2_in=r2))
            b['eps_mv'] = b.eps_bs - b[X].values @ c
            b['test_month'] = str(m)
            test_rows.append(b[['test_month', 'cp', 'DELTA', 'eps_bs', 'eps_mv']])
    return pd.DataFrame(coefs), pd.concat(test_rows)

def gains(t, label):
    g = lambda d: 1 - (d.eps_mv**2).sum() / (d.eps_bs**2).sum()
    monthly = t.groupby('test_month').apply(g)
    return dict(sample=label, n_obs=len(t), n_months=monthly.size,
                Gain_mean=monthly.mean(), Gain_HW=g(t),
                share_months_positive=(monthly > 0).mean(),
                Gain_min_month=monthly.min()), monthly

if __name__ == '__main__':
    path = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else os.path.dirname(os.path.abspath(__file__))
    own = '--own-delta' in sys.argv
    tag = '_owndelta' if own else ''
    p = load_pairs(path, own)
    print(f'one-day pairs after filters: {len(p):,}  ({p.cp.value_counts().to_dict()})')
    coefs, t = run(p)
    rows, monthly = [], {}
    for lab, d in [('all', t), ('calls', t[t.cp == 'C']), ('puts', t[t.cp == 'P'])]:
        r, m = gains(d, lab); rows.append(r); monthly[lab] = m
    t['bucket'] = (t.DELTA.round(1))
    for (cp, bk), d in t.groupby(['cp', 'bucket']):
        r, _ = gains(d, f'{cp} delta~{bk:+.1f}'); rows.append(r)
    summ = pd.DataFrame(rows)
    coefs.to_csv(f'{out}/hw_coefficients{tag}.csv', index=False)
    summ.to_csv(f'{out}/hw_gains{tag}.csv', index=False)
    pd.DataFrame(monthly).to_csv(f'{out}/hw_monthly_gains{tag}.csv')
    pd.set_option('display.width', 200)
    print(coefs.groupby('cp')[['a', 'b', 'c', 'r2_in', 'n_train']].describe().T.round(4).to_string())
    print(summ.round(4).to_string(index=False))
