"""Daily health check of the ready-time model on real orders: is it still calibrated, and did the inputs change?"""
import numpy as np, pandas as pd, lightgbm as lgb, json, sys
sys.path.insert(0, 'src')
from ready_model import FEAT, TRAIN
def psi(a, b, k=10):
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]; e = np.unique(np.quantile(a, np.linspace(0, 1, k + 1)))
    if len(e) < 3: return 0.0
    e[0], e[-1] = -np.inf, np.inf; p, q = (np.histogram(x, e)[0] / len(x) + 1e-4 for x in (a, b)); return float(((p - q) * np.log(p / q)).sum())
def check(ref, day, booster):
    p = booster.predict(day[['arr'] + FEAT]); y = 1 - day.waited.values; b = pd.qcut(p, 10, labels=False, duplicates='drop')
    gap = float(sum((b == i).mean() * abs(p[b == i].mean() - y[b == i].mean()) for i in np.unique(b))); s = {f: round(psi(ref[f].values.astype(float), day[f].values.astype(float)), 3) for f in FEAT if not f.startswith('h_')}
    alerts = [f'input changed: {f}' for f, v in s.items() if v > .2] + (['predictions off by more than 3 points'] if gap > .03 else []); return dict(orders=len(day), calibration_gap=round(gap, 4), psi_max=max(s.values()), alerts=alerts)
if __name__ == '__main__':
    d = pd.read_parquet('data/model.parquet'); d = d[d.ok]; m = lgb.Booster(model_file='data/ready_model.txt'); ref = d[d.dt.isin(TRAIN)]; r = {int(k): check(ref, g, m) for k, g in d[~d.dt.isin(TRAIN)].groupby('dt')}
    g = d[d.dt == 20221024].copy(); g['est_prep'] += 6; r['test alarm: kitchens 6 minutes slower than usual (made-up fault)'] = check(ref, g, m)
    for k, v in r.items(): print(k, v)
    json.dump(r, open('results/monitoring.json', 'w'), indent=1)
