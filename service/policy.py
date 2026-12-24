"""The decision itself, with no web code: predict, build the state, decide, and fall back to the simple rule when anything looks wrong."""
import os, json, numpy as np, lightgbm as lgb
ROOT = os.environ.get('MODEL_DIR', os.path.join(os.path.dirname(__file__), '..', 'models'))
FEAT = ['est_prep', 'hour', 'minute', 'is_weekend', 'zone', 'shop_load15', 'shop_load60', 'zone_load15', 'ride', 'h_wait', 'h_n', 'h_est']
GRID = np.arange(1, 46, 1.0); QS = [.1, .25, .5, .75, .9]; NF, H = 20, 64
class Policy:
    def __init__(s, root=ROOT):
        s.m = lgb.Booster(model_file=os.path.join(root, 'ready_model.txt')); s.w = np.load(os.path.join(root, 'policy.npy')).astype(np.float32); s.rule = json.load(open(os.path.join(root, 'rule.json')))
        p = 0; s.L = []
        for a, b in ((NF, H), (H, H), (H, 2)): k = (a + 1) * b; W = s.w[p:p + k].reshape(b, a + 1); s.L.append((W[:, :a], W[:, a])); p += k
    def quantiles(s, o, stretch=1.0):
        X = np.column_stack([GRID, np.repeat([[np.nan if o.get(f) is None else o[f] for f in FEAT]], len(GRID), 0)]); c = np.maximum.accumulate(np.clip(s.m.predict(X, num_threads=1) / .9, 0, 1))
        return [float(GRID[np.argmax(c >= q)] if c[-1] >= q else GRID[-1]) * stretch for q in QS]
    def values(s, x):
        for i, (W, b) in enumerate(s.L): x = W @ x + b; x = np.maximum(x, 0) if i < 2 else x
        return x
    @staticmethod
    def state(waited, q, est, c, second_gap, near, pending, idle, online, promise, ride):
        return np.array([waited / 10, *[(v - waited) / 10 for v in q], (est - waited) / 10, c['eta'] / 10, c['cost'] / 3, c['added'] / 10, c['others'] / 3, min(second_gap / 3, 3), float(c['stops'] == 0), c['stops'] / 6, near / 5, pending / 50,
                         idle / online if online else 0, min(pending / online, 2) if online else 2, (promise - waited - ride) / 20, ride / 10], np.float32)
    def decide(s, waited, q, c, max_hold=30, **k):
        """Times are minutes since the order. Returns send or hold, and why."""
        if waited >= max_hold: return dict(action='send', reason='longest allowed hold reached', source='guardrail')
        x = s.state(waited, q, c=c, **k)
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 30:
            r = s.rule; ok = waited + c['eta'] >= q[r['q']] - r['buffer'] and c['added'] - max(q[2] - waited - c['eta'], 0) <= r['detour'] + r['grow'] * waited; return dict(action='send' if ok else 'hold', reason='unusual input, simple rule used', source='fallback')
        h, v = s.values(x); return dict(action='send' if v >= h else 'hold', reason=f"expected cost: hold {-5*h:.2f}, send {-5*v:.2f} euro", source='learned')
