"""What if the world is not as we trained for, and what is better kitchen information worth?"""
import sys, json, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, 'src')
from env import *
C = {'as planned': {}, 'kitchens 25% slower than expected': dict(k=1.25), 'travel times much less certain': dict(sig=.55), 'couriers decline twice as often': dict(decl=.26), '15% fewer couriers than planned': dict(su=1.02),
     'prediction error cut by 25%': dict(info=.75), 'prediction error cut by half': dict(info=.5)}
def init():
    global d, T, W; d = pd.read_parquet('data/model.parquet', filters=[('dt', '>=', 20221022)]); T = json.load(open('data/tuned_slow.json')); W = np.load('data/policy_slow_1.npy')
    PAR.update(legfit(pd.read_parquet('data/orders.parquet', columns=['lead', 'leg', 'leg_d', 'dt']).query('dt < 20221022'), pd.read_parquet('data/droplegs.parquet').query('dt < 20221022')))
def job(a):
    n, z, dt = a; c = dict(C[n]); D = Day(d, z, dt, c.pop('su', 1.2), 2.0, 11); k, i = c.pop('k', 1), c.pop('info', 1); r = D.rd - D.to
    D.Q = np.ascontiguousarray(np.sort(r[:, None] + i * (D.Q - r[:, None]), 1)); D.est = D.to + r + i * (D.est - D.to - r); D.rd = D.to + r * k
    return [dict(case=n, zone=z, dt=dt, policy=p, **summarise([D.run(**policy(p, T, W), seed=s, cap=2, **c) for s in (31, 32)])) for p in ('platform rule', 'prediction rule', 'cost rule', 'learned')]
if __name__ == '__main__':
    with Pool(2, init) as p: t = pd.DataFrame(sum(p.imap_unordered(job, [(n, z, k) for n in C for z in (2, 1, 3, 8, 13, 18) for k in (20221022, 20221023, 20221024)]), []))
    t.to_csv('results/stress.csv', index=False); g = t.groupby(['case', 'policy']).apply(lambda x: np.average(x.cost, weights=x.orders), include_groups=False).unstack().loc[list(C)]; g['learned vs platform'] = g.learned / g['platform rule'] - 1; g['learned vs cost rule'] = g.learned / g['cost rule'] - 1; print(g.round(3).to_string())
