import ctypes, subprocess, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); SO = os.path.join(HERE, 'sim.so')
if not os.path.exists(SO) or os.path.getmtime(SO) < os.path.getmtime(os.path.join(HERE, 'sim.c')):
    subprocess.run(['gcc', '-O3', '-march=native', '-shared', '-fPIC', '-o', SO, os.path.join(HERE, 'sim.c'), '-lm'], check=True)
L = ctypes.CDLL(SO); NF = 20; D = ctypes.c_double; I = ctypes.c_int
def ptr(a, t=D): return a.ctypes.data_as(ctypes.POINTER(t))
# euro assumptions, all shown in the README and varied in the sensitivity test
PAR = dict(cour=.30, cold=.10, late=.50, ctd=.05, a_p=2.2, b_p=.0040, a_d=2.2, b_d=.0040, sig=.35, decl=.13, shadow=1.0, maxhold=30, cap=5, radius=3000, det=99.0, grow=0.0, win=0.0, mode_b=0, th_b=0.0, q_b=2, det_b=99.0, grow_b=0.0)
MISSED = 15.0      # cost charged for an order nobody delivered

def legfit(orders, drops):
    o = orders[(orders.lead > 12) & (orders.leg < 40)]; b_p, a_p = np.polyfit(o.leg_d.clip(upper=4000), o.leg, 1)
    q = drops[(drops.leg > 0) & (drops.leg < 40)]; b_d, a_d = np.polyfit(q.d.clip(upper=5000), q.leg, 1)
    return dict(a_p=a_p, b_p=b_p, a_d=a_d, b_d=b_d)

class Day:
    """One zone on one day: real orders, and couriers with the hours and start places they really had."""
    def __init__(s, d, zone, dt, supply=1.0, stretch=1.0, seed=0):
        a = d[(d.zone == zone) & (d.dt == dt)].sort_values('t_order'); t00 = a.t_order.min(); mn = lambda c: ((a[c] - t00) / 60).values.astype(float)
        la0, ln0 = a.sender_lat.mean(), a.sender_lng.mean(); kx = .11132 * np.cos(np.radians(la0 / 1e6))
        s.to = mn('t_order'); s.pr = mn('promise') + (stretch - 1) * a.est_prep.values; s.n = len(a); s.order_id = a.order_id.values
        s.sx, s.sy = ((a.sender_lng - ln0) * kx).values.astype(float), ((a.sender_lat - la0) * .11132).values.astype(float)
        s.dx, s.dy = ((a.recipient_lng - ln0) * kx).values.astype(float), ((a.recipient_lat - la0) * .11132).values.astype(float)
        s.rd = s.to + a.ready.values * stretch; s.est = s.to + a.est_prep.values * stretch
        s.Q = np.ascontiguousarray(a[['q10', 'q25', 'q50', 'q75', 'q90']].values * stretch, dtype=float)
        # courier shifts: split when more than 45 minutes without work
        c = a.sort_values(['courier_id', 't_grab']); last = c.groupby('courier_id').t_drop.cummax().groupby(c.courier_id).shift()
        c['seg'] = (last.isna() | (c.t_grab - last > 2700)).cumsum()
        g = c.groupby('seg').agg(on=('t_grab', 'min'), off=('t_drop', 'max'), x=('grab_lng', 'first'), y=('grab_lat', 'first'))
        r = np.random.default_rng(seed); g = g.iloc[r.permutation(len(g))[:int(round(len(g) * min(supply, 1)))]] if supply < 1 else pd.concat([g, g.iloc[r.permutation(len(g))[:int(round(len(g) * (supply - 1)))]]])   # extra couriers copy real shifts
        s.on = ((g.on - t00) / 60 - 10).values.astype(float); s.off = ((g.off - t00) / 60 + 10).values.astype(float)
        s.cx, s.cy = ((g.x - ln0) * kx).values.astype(float), ((g.y - la0) * .11132).values.astype(float); s.nc = len(g)
    def run(s, mode, th=0.0, q=2, w=None, h=1, eps=-1.0, seed=1, log=0, **kw):
        p = {**PAR, **kw}; par = np.array([p[k] for k in ['cour', 'cold', 'late', 'ctd', 'a_p', 'b_p', 'a_d', 'b_d', 'sig', 'decl', 'shadow', 'maxhold', 'cap', 'radius', 'det', 'grow', 'win', 'mode_b', 'th_b', 'q_b', 'det_b', 'grow_b']], float)
        out = np.zeros((s.n, 6)); tot = np.zeros(2); w = np.zeros(1, np.float32) if w is None else w.astype(np.float32); m = max(log, 1); s.actm = np.zeros(int(s.to[-1] + 300))
        lf = np.zeros((m, NF), np.float32); lo = np.zeros(m, np.int32); la = np.zeros(m, np.int8); lx = np.zeros((m, 3), np.float32)
        k = L.simulate(I(s.n), *[ptr(x) for x in (s.to, s.sx, s.sy, s.dx, s.dy, s.rd, s.pr, s.est, s.Q)], I(s.nc), *[ptr(x) for x in (s.on, s.off, s.cx, s.cy)], ptr(par),
                       I(mode), D(th), I(q), ptr(w, ctypes.c_float), I(h), D(eps if log else -1.0), ctypes.c_ulonglong(seed), ptr(out), ptr(tot), ptr(s.actm), ptr(lf, ctypes.c_float), ptr(lo, I), ptr(la, ctypes.c_byte), ptr(lx, ctypes.c_float), I(log))
        ok = out[:, 1] > 0; o = out[ok]; age = np.maximum(o[:, 1] - s.rd[ok], 0); late = np.maximum(o[:, 1] - s.pr[ok], 0); ctd = o[:, 1] - s.to[ok]; n = ok.sum()
        cost = p['cour'] * tot[0] + p['cold'] * age.sum() + p['late'] * late.sum() + p['ctd'] * ctd.sum()
        r = dict(orders=int(n), missed=int(s.n - n), cost=(cost + MISSED * (s.n - n)) / s.n, active=tot[0] / n, wait=o[:, 2].mean(), wait5=(o[:, 2] > 5).mean(), shelf=(o[:, 0] - s.rd[ok]).mean(), age=age.mean(), ctd=ctd.mean(), late=(late > 0).mean(), latemin=late.mean(), hold=(o[:, 3] - s.to[ok]).mean())
        return (r, out, (lf[:k], lo[:k], la[:k], lx[:k])) if log else r

def summarise(rs):
    n = np.array([r['orders'] for r in rs], float); return {k: (sum(r[k] for r in rs) if k in ('orders', 'missed') else float(np.dot([r[k] for r in rs], n) / n.sum())) for k in rs[0]}

def u01(h):
    """Same random numbers as the simulator, to know which window ran which policy."""
    M = (1 << 64) - 1; h &= M; h ^= h >> 33; h = h * 0xff51afd7ed558ccd & M; h ^= h >> 33; h = h * 0xc4ceb9fe1a85ec53 & M; h ^= h >> 33
    return ((h >> 11) + .5) / 9007199254740992.0
def window_b(seed, k): return u01(seed * 2654435761 + int(k)) < .5
def policy(name, tuned, w=None):
    """Arguments for Day.run for a named policy."""
    if name == 'learned': return dict(mode=3, th=0.0, q=2, w=w, h=64)
    m, b, q, det, gr = tuned[name]; return dict(mode=int(m), th=b, q=int(q), det=det, grow=gr)
