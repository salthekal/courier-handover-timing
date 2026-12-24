"""Final comparison on the three days no policy or model has seen, with paired bootstrap intervals over zone-days."""
import sys, json, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, 'src')
from env import *
SC = {'slow': dict(st=2.0, cap=2, sup=(1.0, 1.2, 1.4)), 'data': dict(st=1.0, cap=5, sup=(.7, .85, 1.0))}; SEEN = [2, 1, 3, 8]; NEW = [13, 18]
names = ['send now', 'platform rule', 'prediction rule', 'cost rule', 'learned', 'perfect timing']
def init(name, seeds):
    global d, T, W; d = pd.read_parquet('data/model.parquet', filters=[('dt', '>=', 20221022)]); T = json.load(open(f'data/tuned_{name}.json')); W = [np.load(f'data/policy_{name}_{s}.npy') for s in seeds]
    PAR.update(legfit(pd.read_parquet('data/orders.parquet', columns=['lead', 'leg', 'leg_d', 'dt']).query('dt < 20221022'), pd.read_parquet('data/droplegs.parquet').query('dt < 20221022')))
def job(a):
    name, z, dt, su, kw = a; S = SC[name]; D = Day(d, z, dt, su, S['st'] * kw.pop('st', 1), 11); out = []
    for n in names:
        for i, w in enumerate(W if n == 'learned' else [None]):
            r = summarise([D.run(**policy(n, T, w), seed=sd, cap=S['cap'], **kw) for sd in (21, 22)]); r['orders'] //= 2; out.append(dict(zone=z, dt=dt, supply=su, policy=n, net=i, **r))
    return out
def ci(t, a, b, col='cost', B=4000):
    p = t.pivot_table(index=['zone', 'dt', 'supply'], columns='policy', values=col); n = t[t.policy == a].groupby(['zone', 'dt', 'supply']).orders.mean().reindex(p.index)
    g = p.index.get_level_values(0).astype(str) + '_' + p.index.get_level_values(1).astype(str); u = g.unique(); rng = np.random.default_rng(0); f = lambda ix: (p[a].values[ix] * n.values[ix]).sum() / (p[b].values[ix] * n.values[ix]).sum() - 1
    m = {k: np.where(g == k)[0] for k in u}; bs = [f(np.concatenate([m[k] for k in rng.choice(u, len(u))])) for _ in range(B)]; return f(np.arange(len(p))), *np.percentile(bs, [2.5, 97.5])
if __name__ == '__main__':
    name = sys.argv[1]; seeds = [int(x) for x in sys.argv[2].split(',')]; sup = SC[name]['sup']
    with Pool(2, init, (name, seeds)) as p: t = pd.DataFrame(sum(p.imap_unordered(job, [(name, z, dt, su, {}) for z in SEEN + NEW for dt in (20221022, 20221023, 20221024) for su in sup]), []))
    t.to_csv(f'results/test_{name}.csv', index=False); wm = lambda g: pd.Series({c: np.average(g[c], weights=g.orders) for c in ['cost', 'active', 'wait', 'wait5', 'shelf', 'age', 'ctd', 'late', 'latemin', 'hold']} | {'missed': g.missed.sum()})
    print(t.groupby('policy')[t.columns.drop('policy')].apply(wm).loc[names].round(3).to_string()); print(t.groupby(['supply', 'policy'])[t.columns.drop(['policy', 'supply'])].apply(wm).cost.unstack().loc[:, names].round(2).to_string())
    print('by network', t[t.policy == 'learned'].groupby('net').cost.mean().round(3).to_dict())
    for b in names:
        if b != 'learned': print(f'learned vs {b}:', [f'{x:+.1%}' for x in ci(t, 'learned', b)], '| new zones only', [f'{x:+.1%}' for x in ci(t[t.zone.isin(NEW)], 'learned', b)])
