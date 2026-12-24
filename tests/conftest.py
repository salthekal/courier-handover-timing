"""Small invented city and tiny models, so the tests run anywhere without the Meituan data."""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb, pytest
R = os.path.join(os.path.dirname(__file__), '..'); sys.path[:0] = [R, os.path.join(R, 'src')]
from ready_model import FEAT
@pytest.fixture(scope='session')
def city():
    r = np.random.default_rng(0); n = 400; t = np.sort(r.integers(0, 4 * 3600, n)) + 1_700_000_000; base = 40_000_000
    d = pd.DataFrame(dict(order_id=np.arange(n), zone=1, dt=20221017, t_order=t, courier_id=r.integers(0, 60, n))); d['ready'] = r.lognormal(2.2, .5, n); d['est_prep'] = np.maximum(d.ready + r.normal(2, 4, n), 1)
    for a in ('sender', 'recipient', 'grab'): d[a + '_lat'] = base + r.integers(-15000, 15000, n); d[a + '_lng'] = 116_000_000 + r.integers(-15000, 15000, n)
    d['t_grab'] = t + 60; d['t_drop'] = t + 2400; d['promise'] = t + 2700
    for q, k in ((10, .5), (25, .7), (50, 1), (75, 1.35), (90, 1.9)): d[f'q{q}'] = d.est_prep * k
    return d
@pytest.fixture(scope='session')
def weights(): return np.random.default_rng(1).normal(0, .15, 21 * 64 + 65 * 64 + 65 * 2).astype(np.float32)
@pytest.fixture(scope='session')
def models(tmp_path_factory, weights):
    p = tmp_path_factory.mktemp('m'); r = np.random.default_rng(2); X = r.uniform(0, 30, (3000, 1 + len(FEAT))); y = (X[:, 0] > X[:, 1] * .7 + r.normal(0, 3, 3000)).astype(int)
    lgb.LGBMClassifier(n_estimators=40, verbose=-1, monotone_constraints=[1] + [0] * len(FEAT)).fit(X, y).booster_.save_model(str(p / 'ready_model.txt')); np.save(p / 'policy.npy', weights); json.dump(dict(q=3, buffer=3.0, detour=16.0, grow=.2), open(p / 'rule.json', 'w')); os.environ['MODEL_DIR'] = str(p); return str(p)
