import sys, json, pandas as pd, numpy as np; sys.path.insert(0, 'src'); from evaluate import ci, NEW
o = {}
for n, su in (('slow', 1.0), ('slow', 1.2), ('slow', 1.4), ('data', .7), ('data', 1.0)):
    t = pd.read_csv(f'results/test_{n}.csv'); x = t[t.supply == su]
    for b in ('platform rule', 'cost rule'): o[f'{n} {su} vs {b}'] = [round(100 * v, 1) for v in ci(x, 'learned', b)]
t = pd.read_csv('results/test_slow.csv'); o['learned vs send now wait'] = [round(100 * v, 1) for v in ci(t, 'learned', 'send now', 'wait')]; o['late minutes vs platform'] = [round(100 * v, 1) for v in ci(t, 'learned', 'platform rule', 'latemin')]; o['active vs platform'] = [round(100 * v, 1) for v in ci(t, 'learned', 'platform rule', 'active')]; o['perfect vs prediction'] = [round(100 * v, 1) for v in ci(t, 'perfect timing', 'prediction rule')]
o['orders tested'] = int(t[(t.policy == 'send now') & (t.supply == 1.0)].orders.sum())
o['each network vs cost rule, short'] = [round(100 * ci(t[(t.supply == 1.0) & ((t.policy != 'learned') | (t.net == k))], 'learned', 'cost rule')[0], 1) for k in range(3)]
for k, v in o.items(): print(k, v)
json.dump(o, open('results/summary.json', 'w'), indent=1)
