"""Predict when food will be ready, from pickups where the true ready time is only partly seen.

Each order tells us one thing: was the food ready when the courier could have arrived (yes or no)?
We learn P(ready within a minutes of ordering | order), forced to rise with a, and read off quantiles.
A separate model of a different family fills in the unseen ready times for the simulator only.
"""
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.linear_model import LogisticRegression
TRAIN = [20221017, 20221018, 20221019, 20221020, 20221021]; TEST = [20221022, 20221023, 20221024]
QS = [.1, .25, .5, .75, .9]; GRID = np.arange(1, 46, 1.0)
FEAT = ['est_prep', 'hour', 'minute', 'is_weekend', 'zone', 'shop_load15', 'shop_load60', 'zone_load15', 'ride', 'h_wait', 'h_n', 'h_est']

def features(d):
    d = d.sort_values('t_order').reset_index(drop=True)
    d['est_prep'] = (d.est_ready - d.t_order) / 60
    lt = d.t_order + 8 * 3600; d['hour'] = (lt // 3600) % 24; d['minute'] = (lt % 86400) / 60
    for key, win, name in [('poi_id', 900, 'shop_load15'), ('poi_id', 3600, 'shop_load60'), ('zone', 900, 'zone_load15')]:
        out = np.zeros(len(d))
        for _, ix in d.groupby(key).indices.items():
            t = d.t_order.values[ix]; out[ix] = np.arange(len(t)) - np.searchsorted(t, t - win)
        d[name] = out
    d['arr'] = (d.start + d.free50 * 60 - d.t_order) / 60          # minutes from order to arrival without waiting
    d['waited'] = (d.leg > d.free90).astype(int)
    d['ok'] = d.leg.notna() & d.arr.between(0.5, 60) & (d.same_shop == 0)
    # restaurant history from earlier days only (first day: no history)
    d['h_wait'] = np.nan; d['h_n'] = 0.0; d['h_est'] = np.nan
    days = sorted(d.dt.unique())
    for k in days[1:]:
        p = d[(d.dt < k) & d.ok]; a = p.groupby('poi_id').agg(s=('waited', 'sum'), n=('waited', 'size'), e=('est_prep', 'mean'))
        ix = d.index[d.dt == k]; m = d.loc[ix, 'poi_id']; g = p.waited.mean()
        d.loc[ix, 'h_wait'] = ((m.map(a.s).fillna(0) + 20 * g) / (m.map(a.n).fillna(0) + 20)).values
        d.loc[ix, 'h_n'] = m.map(a.n).fillna(0).values; d.loc[ix, 'h_est'] = m.map(a.e).values
    return d

def fit(tr):
    P = dict(n_estimators=400, learning_rate=.04, num_leaves=31, min_child_samples=200, colsample_bytree=.8, verbose=-1, n_jobs=2,
             monotone_constraints=[1] + [0] * len(FEAT))
    return lgb.LGBMClassifier(**P).fit(tr[['arr'] + FEAT], 1 - tr.waited)

FLOOR = .10      # by construction 10% of no-wait legs pass the 90% line, so a "not waited" rate of 90% means surely ready
def cdf(m, x):
    n = len(x); X = np.repeat(x[FEAT].values, len(GRID), 0); X = np.column_stack([np.tile(GRID, n), X])
    p = m.booster_.predict(X, num_threads=2).reshape(n, -1); lo = .0
    return np.maximum.accumulate(np.clip((p - lo) / (1 - FLOOR - lo), 0, 1), 1)
def quantiles(c):
    return np.column_stack([np.where(c[:, -1] >= q, GRID[np.argmax(c >= q, 1)], GRID[-1]) for q in QS])

if __name__ == '__main__':
    d = features(pd.read_parquet('data/orders.parquet')); tr = d[d.ok & d.dt.isin(TRAIN)]; te = d[d.ok & d.dt.isin(TEST)]
    m = fit(tr); p = m.predict_proba(te[['arr'] + FEAT])[:, 1]; y = 1 - te.waited
    b = LogisticRegression().fit((tr.arr - tr.est_prep).values[:, None], 1 - tr.waited); pb = b.predict_proba((te.arr - te.est_prep).values[:, None])[:, 1]
    print(f'orders used: train {len(tr):,}, test {len(te):,}; waited in test {te.waited.mean():.3f}')
    print(f"platform estimate only: AUC {roc_auc_score(y,pb):.3f}, log loss {log_loss(y,pb):.4f}"); print(f"our model:              AUC {roc_auc_score(y,p):.3f}, log loss {log_loss(y,p):.4f}")
    cal = pd.DataFrame({'p': p, 'y': y}).groupby(pd.qcut(p, 10)).mean().round(3); print(cal.to_string())
    # out-of-day predictions for the training days, so later policies are not tuned on predictions that saw the answer
    q = np.zeros((len(d), len(QS)))
    for k in TRAIN:
        ix = np.where(d.dt == k)[0]; q[ix] = quantiles(cdf(fit(tr[tr.dt != k]), d.iloc[ix]))
    ix = np.where(d.dt.isin(TEST))[0]; q[ix] = quantiles(cdf(m, d.iloc[ix]))
    for j, a in enumerate(QS): d[f'q{int(a*100)}'] = q[:, j]
    m.booster_.save_model('data/ready_model.txt')
    # simulator truth: another model family (log-logistic survival), fitted on censored times of all days
    # 10% of no-wait legs look like waits by construction; keep a "wait" as real only with its probability of being real
    pw = np.zeros(len(d))
    for k in TRAIN + TEST:
        i = np.where((d.dt == k) & d.ok)[0]; mk = m if k in TEST else fit(tr[tr.dt != k]); pw[i] = 1 - mk.predict_proba(d.iloc[i][['arr'] + FEAT])[:, 1]
    rng = np.random.default_rng(7); post = np.clip((pw - FLOOR) / ((1 - FLOOR) * np.maximum(pw, 1e-6)), 0, 1)
    d['real_wait'] = ((d.waited == 1) & d.ok & (rng.uniform(size=len(d)) < post)).astype(int); print('real waits, share of orders', round(d.real_wait[d.ok].mean(), 3))
    a = d[d.ok]; waited = (a.real_wait == 1); hi = (a.t_pick - a.t_order) / 60
    lo_ = np.where(waited, np.maximum(hi - 1, .3), .1); hi_ = np.where(waited, hi, np.maximum(a.arr, .5))
    G = ['est_prep', 'hour', 'zone', 'shop_load15', 'shop_load60', 'zone_load15', 'is_weekend']
    D = xgb.DMatrix(a[G]); D.set_float_info('label_lower_bound', lo_); D.set_float_info('label_upper_bound', hi_)
    best = None
    for s in (.45, .6, .8):
        cv = xgb.cv(dict(objective='survival:aft', eval_metric='aft-nloglik', aft_loss_distribution='logistic', aft_loss_distribution_scale=s, max_depth=5, eta=.1, min_child_weight=50, nthread=2), D, 80, nfold=3, seed=1)
        v = cv.iloc[-1]['test-aft-nloglik-mean']; best = min(best or (9, 0), (v, s)); print('truth model scale', s, round(v, 4))
    s = best[1]; w = xgb.train(dict(objective='survival:aft', aft_loss_distribution='logistic', aft_loss_distribution_scale=s, max_depth=5, eta=.1, min_child_weight=50, nthread=2), D, 80)
    mu = np.log(w.predict(xgb.DMatrix(d[G]))); u = rng.uniform(1e-4, 1 - 1e-4, len(d))
    cap = np.where(d.ok & (d.real_wait == 0), np.maximum(d.arr, .5), 60.0); F = 1 / (1 + np.exp(-(np.log(cap) - mu) / s)); u = u * F
    z = np.exp(mu + s * np.log(u / (1 - u))); d['ready'] = np.where(d.ok & (d.real_wait == 1), hi.reindex(d.index), np.clip(z, .5, 60))
    t = d[d.dt.isin(TEST)]
    print(t[['est_prep','q10','q25','q50','q75','q90','ready','arr']].describe(percentiles=[.1,.5,.9]).round(1).to_string())
    print('truth ready minutes', t.ready.describe(percentiles=[.1, .5, .9]).round(1).to_dict())
    print('share of true ready times below predicted quantiles', {a: round(float((t.ready <= t[f"q{int(a*100)}"]).mean()), 3) for a in QS}, 'below platform estimate', round(float((t.ready <= t.est_prep).mean()), 3))
    d.to_parquet('data/model.parquet')
