"""Clean the Meituan orders and recover what the data does not show: how long couriers waited for food.

Idea. We see where and when a courier finished the previous stop, and when the food was picked up.
If the food was surely ready before the courier set off, the pickup leg = travel + pickup handling.
We learn that "no waiting" leg time there, and compare every other pickup leg with it.
"""
import sys, zipfile, numpy as np, pandas as pd, lightgbm as lgb

def load(path):
    z = zipfile.ZipFile(path)
    n = [x for x in z.namelist() if x.endswith('.csv') and 'MACOSX' not in x][0]
    d = pd.read_csv(z.open(n)).iloc[:, 1:]
    return d.rename(columns={'estimate_meal_prepare_time': 'est_ready', 'platform_order_time': 't_order',
                             'fetch_time': 't_pick', 'arrive_time': 't_drop', 'grab_time': 't_grab',
                             'estimate_arrived_time': 'promise', 'da_id': 'zone'})

def dist(lat1, lng1, lat2, lng2):
    la = np.radians(np.asarray(lat1) / 1e6)
    return np.hypot((np.asarray(lat1) - lat2) * .11132, (np.asarray(lng1) - lng2) * .11132 * np.cos(la))

def clean(d):
    n0 = len(d)
    d = d[(d.is_courier_grabbed == 1) & (d.is_prebook == 0)]
    d = d.sort_values('t_drop').drop_duplicates('order_id', keep='last')
    d = d[(d.t_grab > 0) & (d.t_pick > d.t_grab) & (d.t_drop > d.t_pick) & (d.t_order > 0)]
    d = d[(d.est_ready > d.t_order) & (d.est_ready - d.t_order < 3600)]
    d = d[(d.t_drop - d.t_order < 7200) & (d.promise > d.t_order)]
    d['ride'] = dist(d.sender_lat, d.sender_lng, d.recipient_lat, d.recipient_lng)
    d = d[d.ride < 8000]
    print(f'waybill rows {n0:,} -> clean delivered orders {len(d):,}')
    return d.reset_index(drop=True)

def legs(d):
    """One row per stop, in the order each courier made them, with the previous stop."""
    p = d[['courier_id', 'dt', 'order_id', 't_pick', 'sender_lat', 'sender_lng', 'poi_id']].copy(); p.columns = ['courier_id', 'dt', 'order_id', 't', 'lat', 'lng', 'poi']; p['kind'] = 1
    q = d[['courier_id', 'dt', 'order_id', 't_drop', 'recipient_lat', 'recipient_lng']].copy(); q.columns = ['courier_id', 'dt', 'order_id', 't', 'lat', 'lng']; q['kind'] = 0; q['poi'] = -1
    s = pd.concat([p, q]).sort_values(['courier_id', 'dt', 't', 'kind'], ignore_index=True)
    g = s.groupby(['courier_id', 'dt'])
    for c in ['t', 'lat', 'lng', 'kind', 'poi']: s['p_' + c] = g[c].shift()
    s = s.merge(d[['order_id', 't_grab', 'grab_lat', 'grab_lng', 'est_ready', 't_order', 'zone', 'is_weekend']], on='order_id')
    # idle before accepting: the leg starts at the accept time and place
    idle = s.p_t.isna() | ((s.kind == 1) & (s.t_grab > s.p_t))
    s['start'] = np.where(idle, s.t_grab, s.p_t); s['idle'] = idle.astype(int)
    s['d'] = np.where(idle, dist(s.lat, s.lng, s.grab_lat, s.grab_lng), dist(s.lat, s.lng, s.p_lat, s.p_lng))
    s['same_shop'] = ((s.kind == 1) & (s.p_kind == 1) & (s.poi == s.p_poi)).astype(int)
    s['leg'] = (s.t - s.start) / 60
    s['hour'] = ((s.t + 8 * 3600) // 3600) % 24
    return s

F = ['d', 'idle', 'same_shop', 'hour', 'zone', 'p_kind']
def waiting(s):
    k = s[(s.kind == 1) & (s.leg > 0) & (s.leg < 90)].copy()
    k['p_kind'] = k.p_kind.fillna(2)
    k['lead'] = (k.start - k.est_ready) / 60           # minutes the food had been expected ready when the leg began
    sure = k[(k.lead > 12)]
    tr = sure[sure.dt < 20221022]; te = sure[sure.dt >= 20221022]
    P = dict(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=100, verbose=-1, n_jobs=2)
    m = {q: lgb.LGBMRegressor(objective='quantile', alpha=q, **P).fit(tr[F], tr.leg) for q in (.5, .9)}
    for q in m: k[f'free{int(q*100)}'] = np.maximum(m[q].predict(k[F]), .3)
    te = k.loc[te.index]
    print(f'sure-ready legs: train {len(tr):,}, check {len(te):,}; check coverage p50 {np.mean(te.leg<=te.free50):.3f}, p90 {np.mean(te.leg<=te.free90):.3f}')
    k['wait'] = np.maximum(k.leg - k.free50, 0)
    return k

if __name__ == '__main__':
    d = clean(load(sys.argv[1])); s = legs(d); k = waiting(s)
    b = pd.cut(k.lead, [-60, -12, -8, -4, 0, 4, 8, 12, 60])
    print(k.groupby(b, observed=True).agg(n=('leg', 'size'), dist=('d', 'median'), leg=('leg', 'mean'), free=('free50', 'mean'), excess=('leg', lambda x: (x - k.loc[x.index, 'free50']).mean()), over90=('leg', lambda x: (x > k.loc[x.index, 'free90']).mean())).round(2))
    x = k.set_index('order_id')[['start', 'd', 'leg', 'free50', 'free90', 'wait', 'idle', 'same_shop', 'lead']]
    d = d.merge(x.rename(columns={'d': 'leg_d'}), left_on='order_id', right_index=True, how='left')
    d.to_parquet('data/orders.parquet'); s[s.kind == 0][['d', 'leg', 'hour', 'zone', 'dt', 'p_kind']].to_parquet('data/droplegs.parquet')
