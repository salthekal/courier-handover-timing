"""Whole zone-days as the unit: no spill-over between policies. How many are needed?"""
import json, numpy as np, pandas as pd
t = pd.read_csv('results/test_slow.csv'); t = t[t.supply == 1.0]; p = t[t.policy != 'learned'].pivot_table(index=['zone', 'dt'], columns='policy', values='cost'); l = t[(t.policy == 'learned') & (t.net == 1)].set_index(['zone', 'dt']).cost
a = np.log(p['platform rule']); r = a - a.groupby('zone').transform('mean'); sd = np.sqrt((r ** 2).sum() / (len(r) - r.index.get_level_values(0).nunique())); eff = np.log(l / p['platform rule']).mean()
n = lambda d: int(np.ceil(2 * (1.96 + .84) ** 2 * (sd / d) ** 2))
o = dict(day_to_day_sd_within_zone=round(float(sd), 3), mean_log_effect=round(float(eff), 3), zone_days_per_arm_for_true_effect=n(eff), zone_days_per_arm_for_5pct=n(.05)); print(o)
# check by simulation: randomise zone-days, zone effect removed, 24 zones x 14 days resampled from the test zone-days
rng = np.random.default_rng(0); Z = a.index.get_level_values(0).unique(); E = []
for _ in range(2000):
    y, b, z = [], [], []
    for k in range(24):
        q = rng.choice(Z); ix = [(q, d) for d in rng.choice([20221022, 20221023, 20221024], 14)]; f = rng.permutation([0, 1] * 7); y += [np.log(l[i]) if s else a[i] for i, s in zip(ix, f)]; b += list(f); z += [k] * 14
    y, b, z = map(np.array, (y, b, z)); s = pd.Series(y).groupby(z).transform('mean').values; c = b - .5; E.append((c * (y - s)).sum() / (c * c).sum())
o['design 24 zones x 14 days'] = dict(mean=round(float(np.exp(np.mean(E)) - 1), 4), spread=round(float(np.std(E)), 4), detected=float((np.abs(E) > 1.96 * np.std(E)).mean())); print(o['design 24 zones x 14 days'], 'true (unweighted zone-days)', round(float(np.exp(eff) - 1), 4)); json.dump(o, open('results/experiment_size.json', 'w'), indent=1)
