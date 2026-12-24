import numpy as np, pytest
from env import Day
C = dict(eta=8.0, cost=4.0, added=12.0, others=0.2, stops=0); K = dict(est=12.0, second_gap=1.0, near=1, pending=5, idle=10, online=40, promise=45.0, ride=9.0)
O = dict(est_prep=12, hour=12, minute=730, is_weekend=0, zone=2, shop_load15=2, shop_load60=6, zone_load15=80, ride=1500, h_wait=None, h_n=0, h_est=None)
@pytest.fixture(scope='module')
def P(models): from service.policy import Policy; return Policy(models)
def test_service_and_simulator_make_the_same_decision(city, P, weights):
    """The network runs in C in the simulator and in Python in the service: they must agree."""
    D = Day(city, 1, 20221017); _, _, (f, o, a, x) = D.run(3, w=weights, h=64, eps=0.0, seed=1, log=50000); free = x[:, 2] - D.to[o] < 29.9; v = np.array([P.values(r) for r in f[free]])
    gap = np.abs(v[:, 1] - v[:, 0]) > 1e-4; assert free.sum() > 200; assert ((v[:, 1] >= v[:, 0])[gap] == (a[free] == 1)[gap]).all()
def test_ready_quantiles_rise(P): q = P.quantiles(O); assert q == sorted(q) and q[0] >= 1
def test_guardrail_sends_after_longest_hold(P): assert P.decide(31, [1, 2, 3, 4, 5], C, **K)['source'] == 'guardrail'
def test_bad_input_uses_simple_rule(P):
    for bad in (dict(K, promise=float('nan')), dict(K, promise=99999.0)): r = P.decide(3, [2, 4, 8, 12, 20], C, **bad); assert r['source'] == 'fallback' and r['action'] in ('send', 'hold')
def test_api(models):
    from fastapi.testclient import TestClient; from service.app import app; c = TestClient(app); assert c.get('/health').json()['ok']
    b = dict(order=dict(O, order_id='a1'), waited=2, courier=C, promise=45, ride_minutes=9, pending=5, idle=10, online=40); r = c.post('/decide', json=b); assert r.status_code == 200 and r.json()['action'] in ('send', 'hold')
    assert c.post('/decide', json=dict(b, waited=-1)).status_code == 422; assert sum(c.get('/metrics').json()['decisions'].values()) >= 1
def test_shadow_mode_keeps_the_rule_in_charge(models, monkeypatch):
    monkeypatch.setenv('SHADOW', '1'); from fastapi.testclient import TestClient; from service.app import app
    r = TestClient(app).post('/decide', json=dict(order=dict(O, order_id='a2'), waited=2, courier=C, promise=45, ride_minutes=9)).json(); assert r['source'] == 'rule' and 'learned_would' in r
def test_drift_alarm():
    from monitor import psi; r = np.random.default_rng(0); a = r.normal(0, 1, 5000); assert psi(a, r.normal(0, 1, 5000)) < .05 < .2 < psi(a, r.normal(1, 1, 5000))
