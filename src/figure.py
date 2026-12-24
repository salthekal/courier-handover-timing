import json, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#b5b5b0', 'text.color': '#1a1a1a', 'axes.labelcolor': '#555', 'xtick.color': '#444', 'ytick.color': '#444'})
f, (a, b) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(wspace=.28)); f.subplots_adjust(top=.74, bottom=.16, left=.06, right=.97)
x = ['more than 12', '8 to 12', '4 to 8', '0 to 4', 'already\nready']; y = [4.94, 2.02, .64, .08, 0]
a.bar(x, y, width=.62, color=['#1f5fbf', '#1f5fbf', '#a9c3e8', '#a9c3e8', '#a9c3e8'])
for i, v in enumerate(y): a.text(i, v + .1, f'{v:.1f}', ha='center', weight='bold')
a.set_ylabel('minutes lost per order'); a.set_xlabel('minutes before the food was expected ready when the courier set off'); a.set_yticks([0, 2, 4]); a.set_ylim(0, 5.8); a.tick_params(length=0)
a.set_title('Couriers sent too early lose up to 5 minutes\n', loc='left', weight='bold', fontsize=13); a.text(0, 1.03, 'Real orders: 538,465 in one city, 8 days', transform=a.transAxes, color='#555')
t = pd.read_csv('results/test_slow.csv'); g = t.groupby(['supply', 'policy']).apply(lambda q: (q.cost * q.orders).sum() / q.orders.sum(), include_groups=False).unstack(); X = ['short', 'normal', 'plenty']
for k, c, n in (('platform rule', '#8a8a85', 'Fixed\ntiming rule'), ('cost rule', '#d9822b', 'Best\nsimple rule'), ('learned', '#1f5fbf', 'Reinforcement\nlearning')):
    b.plot(X, g[k].values, color=c, lw=2.2, marker='o', ms=8, mec='white', mew=1.5); b.annotate(f'{n}  €{g[k].iloc[0]:.2f}', (0, g[k].iloc[0]), xytext=(-12, 0 if k != 'learned' else -8), textcoords='offset points', ha='right', va='center', weight='bold' if k == 'learned' else 'normal')
b.set_xlim(-1.15, 2.15)
b.set_ylim(7.8, 12.2); b.set_yticks([8, 9, 10, 11, 12]); b.set_ylabel('modelled cost per order, euro'); b.set_xlabel('number of couriers'); b.grid(axis='y', color='#ececea', lw=.8); b.set_axisbelow(True); b.tick_params(length=0)
b.set_title('Learning pays off when couriers are short\n', loc='left', weight='bold', fontsize=13); b.text(0, 1.03, 'Replay on 3 days no model had seen (axis starts at €7.80)', transform=b.transAxes, color='#555')
f.text(.06, .93, 'When should the courier be sent, so nobody waits?', fontsize=18, weight='bold'); f.text(.97, .02, 'Data: Meituan (INFORMS TSL challenge)', ha='right', color='#777', fontsize=9)
f.savefig('results/summary.png', dpi=150, facecolor='white')
