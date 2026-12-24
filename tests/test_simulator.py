import numpy as np
from env import Day, policy, window_b, u01
def test_every_order_is_delivered_in_a_possible_order(city):
    D = Day(city, 1, 20221017); r, o, _ = D.run(0, seed=3, log=1); assert r['orders'] == D.n and r['missed'] == 0
    assert (o[:, 0] >= D.rd - 1e-6).all(), 'picked up before the food was ready'; assert (o[:, 1] > o[:, 0]).all(); assert (o[:, 3] >= D.to - 1e-6).all(); assert (o[:, 2] >= 0).all()
def test_same_seed_same_day(city):
    D = Day(city, 1, 20221017); assert D.run(0, seed=5) == D.run(0, seed=5) != D.run(0, seed=6)
def test_knowing_the_ready_time_cuts_waiting(city):
    D = Day(city, 1, 20221017); assert D.run(4, 0, seed=1)['wait'] < D.run(0, seed=1)['wait']
def test_longest_hold_is_respected(city, weights):
    D = Day(city, 1, 20221017); _, o, _ = D.run(1, -1000, seed=1, log=1, maxhold=12); assert (o[:, 3] - D.to).min() >= 11 and (o[:, 3] - D.to).max() < 20
def test_switching_between_identical_policies_changes_nothing(city):
    D = Day(city, 1, 20221017); assert D.run(0, seed=2)['cost'] == D.run(0, seed=2, win=60, mode_b=0)['cost']
def test_windows_are_balanced(): assert .4 < np.mean([window_b(7, k) for k in range(1000)]) < .6
