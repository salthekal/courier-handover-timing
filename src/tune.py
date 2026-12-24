"""Give the simple policies their best chance: search their settings on the training days only."""
import sys, json, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, 'src')
from env import *
SC = {'slow': dict(st=2.0, cap=2, sup=(1.0, 1.2, 1.4)), 'data': dict(st=1.0, cap=5, sup=(.7, .85, 1.0))}
Ds = None
def init(name):
    global Ds; S = SC[name]; d = pd.read_parquet('data/model.parquet', filters=[('dt', '<', 20221022)]); PAR.update(legfit(pd.read_parquet('data/orders.parquet', columns=['lead', 'leg', 'leg_d']), pd.read_parquet('data/droplegs.parquet')))
    Ds = [Day(d, z, dt, su, S['st'], 7) for (z, dt) in [(2, 20221018), (1, 20221019), (3, 20221020), (8, 20221021)] for su in S['sup']]
def job(a):
    name, (m, b, q, det, gr) = a; r = summarise([D.run(m, b, q, seed=3, cap=SC[name]['cap'], det=det, grow=gr) for D in Ds]); return r['cost'], (m, b, q, det, gr)
if __name__ == '__main__':
    name = sys.argv[1]; rng = np.random.default_rng(0); C = {'send now': [(0, 0, 2, 99, 0)]}
    C['platform rule'] = [(1, float(b), 2, 99, 0) for b in range(-2, 26, 2)]
    C['prediction rule'] = [(2, float(b), q, 99, 0) for q in (1, 2, 3, 4) for b in (-6, -4, -2, 0, 2, 4, 7, 10)]
    C['cost rule'] = [(5, float(rng.uniform(-6, 12)), int(rng.integers(1, 5)), float(rng.uniform(3, 18)), float(rng.choice([0, .1, .25, .5, 1, 2]))) for _ in range(120)]
    C['perfect timing'] = [(4, float(b), 2, 99, 0) for b in (-2, 0, 1, 2, 3, 5)]
    out = {}
    with Pool(2, init, (name,)) as p:
        for k, v in C.items():
            r = sorted(p.map(job, [(name, x) for x in v], chunksize=1)); out[k] = r[0][1]
            if k == 'cost rule':     # second pass around the best settings
                n = [(5, b[1] + rng.normal(0, 1.5), b[2], max(b[3] + rng.normal(0, 1.5), 1), max(b[4] * np.exp(rng.normal(0, .5)), 0)) for _, b in r[:5] for _ in range(8)]; r = sorted(r + p.map(job, [(name, (5, float(x[1])) + (int(x[2]), float(x[3]), float(x[4]))) for x in n], chunksize=1)); out[k] = r[0][1]
            print(name, k, round(r[0][0], 3), [round(float(x), 2) for x in r[0][1]], '| next best', [round(x[0], 3) for x in r[1:4]], flush=True)
    json.dump(out, open(f'data/tuned_{name}.json', 'w'))
