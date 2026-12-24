"""Can a live experiment measure the gain? Zones switch between the two policies at random every W minutes, inside the simulator,
where we also know the true answer (everyone on A against everyone on B)."""
import sys, json, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, 'src')
from env import *
ZONES = [2, 1, 3, 8, 13, 18]; DAYS = [20221022, 20221023, 20221024]
def init(seed_net):
    global Ds, T, W; d = pd.read_parquet('data/model.parquet', filters=[('dt', '>=', 20221022)]); T = json.load(open('data/tuned_slow.json')); W = np.load(f'data/policy_slow_{seed_net}.npy')
    PAR.update(legfit(pd.read_parquet('data/orders.parquet', columns=['lead', 'leg', 'leg_d', 'dt']).query('dt < 20221022'), pd.read_parquet('data/droplegs.parquet').query('dt < 20221022'))); Ds = [Day(d, z, k, 1.0, 2.0, 11) for z in ZONES for k in DAYS]
def parts(D, seed, win, aa=False):
    A = policy('platform rule', T); B = A if aa else policy('learned', T, W)
    kw = {**A, 'w': W, 'h': 64, 'win': win, 'mode_b': B['mode'], 'th_b': B['th'], 'q_b': B['q'], 'det_b': B.get('det', 99.), 'grow_b': B.get('grow', 0.)}
    r, out, _ = D.run(**kw, seed=seed, cap=2, log=1); age = np.maximum(out[:, 1] - D.rd, 0); late = np.maximum(out[:, 1] - D.pr, 0)
    own = np.where(out[:, 1] > 0, PAR['cold'] * age + PAR['late'] * late + PAR['ctd'] * (out[:, 1] - D.to), MISSED); return own, D.actm.copy()
def one(a):
    seed, win, burn, aa = a; rows = []
    for i, D in enumerate(Ds):
        sd = seed * 100 + i; own, act = parts(D, sd, win, aa); k = (D.to // win).astype(int); into = D.to % win; use = into >= burn; am = np.arange(len(act)); ak = am // win; au = am % win >= burn
        for j in range(int(k.max()) + 1):
            n = (use & (k == j)).sum()
            if n >= 5: rows.append((i, j * win // 120, window_b(sd, j), n, own[use & (k == j)].sum() + PAR['cour'] * act[au & (ak == j)].sum()))
    t = pd.DataFrame(rows, columns=['day', 'slot', 'b', 'n', 'c']); t['y'] = t.c / t.n; base = np.average(t.y[~t.b], weights=t.n[~t.b])
    # weighted regression with zone-day and time-of-day effects; robust standard error
    X = pd.concat([t.b.astype(float).rename('b'), pd.get_dummies(t.day, dtype=float), pd.get_dummies(t.slot, dtype=float).iloc[:, 1:]], axis=1).values; w = np.sqrt(t.n.values)[:, None]; Xw = X * w; yw = t.y.values * w[:, 0]
    iv = np.linalg.pinv(Xw.T @ Xw); be = iv @ Xw.T @ yw; e = yw - Xw @ be; se = np.sqrt((iv @ (Xw * e[:, None] ** 2).T @ Xw @ iv)[0, 0]) if False else np.sqrt((iv @ ((Xw * e[:, None]).T @ (Xw * e[:, None])) @ iv)[0, 0]); return win, burn, aa, be[0] / base, se / base
def truth(s):
    c = [[D.run(**policy(p, T, W), seed=s * 100 + i, cap=2) for i, D in enumerate(Ds)] for p in ('platform rule', 'learned')]; a, b = (summarise(x)['cost'] for x in c); return b / a - 1
if __name__ == '__main__':
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    with Pool(2, init, (int(sys.argv[1]),)) as p:
        tr = np.array(p.map(truth, range(1, 9))); print(f'true effect if everyone switched: {tr.mean():+.2%}')
        res = pd.DataFrame(p.map(one, [(s, w, b, aa) for w, b, aa in [(30, 0, False), (60, 0, False), (120, 0, False), (120, 30, False), (240, 60, False), (120, 30, True)] for s in range(1, R + 1)], chunksize=4), columns=['window', 'burn', 'aa', 'effect', 'se'])
    res['hit'] = (res.effect.abs() > 1.96 * res.se); g = res.groupby(['aa', 'window', 'burn']).agg(effect=('effect', 'mean'), spread=('effect', 'std'), se=('se', 'mean'), flagged=('hit', 'mean')); print(g.round(4).to_string()); res.to_csv('results/switchback.csv', index=False); json.dump(dict(true=float(tr.mean())), open('results/switchback_truth.json', 'w'))
