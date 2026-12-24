"""Reinforcement learning for "send now or hold" (fitted Q iteration with double Q targets).

State: 20 numbers known at decision time (time since order, predicted ready-time quantiles, best courier's arrival and cost,
load, idle couriers, slack to the promise). Action: hold one more minute, or send. Reward: minus the realised euro cost of the order,
including courier minutes, waiting, food age, lateness and the delay it causes to orders already on that courier's route.
"""
import sys, time, numpy as np, pandas as pd, torch, torch.nn as nn
from multiprocessing import Pool
sys.path.insert(0, 'src')
from env import *
from ready_model import TRAIN
torch.set_num_threads(2); H = 64; SCALE = 5.0
ZONES = [2, 1, 3, 8]
SET = {'slow': dict(stretch=(1.6, 2.4), supply=(.95, 1.45), cap=2), 'data': dict(stretch=(1.0, 1.0), supply=(.65, 1.05), cap=5)}

def pack(net): return np.concatenate([np.column_stack([l.weight.detach().numpy(), l.bias.detach().numpy()]).ravel() for l in net if isinstance(l, nn.Linear)]).astype(np.float32)
def mlp(): return nn.Sequential(nn.Linear(NF, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU(), nn.Linear(H, 2))
_d = None
def init(lf):
    global _d; _d = pd.read_parquet('data/model.parquet', filters=[('dt', 'in', TRAIN), ('zone', 'in', ZONES)]); PAR.update(lf)
def episode(a):
    z, dt, st, su, cap, w, eps, seed = a; D = Day(_d, z, dt, su, st, seed)
    r, out, (f, o, act, x) = D.run(3, 0, w=w, h=H, eps=eps, seed=seed, log=400000, cap=cap); p = {**PAR}
    age = np.maximum(out[:, 1] - D.rd, 0); late = np.maximum(out[:, 1] - D.pr, 0); ctd = out[:, 1] - D.to
    own = p['cold'] * age + p['late'] * late + p['ctd'] * ctd + p['cour'] * out[:, 2]
    c = own[o] + p['cour'] * x[:, 1] + x[:, 0]                       # realised cost if this row is the send
    k = np.lexsort((x[:, 2], o)); f, o, act, c = f[k], o[k], act[k], c[k]
    nxt = np.where(np.append(o[1:] == o[:-1], False), np.arange(1, len(o) + 1), -1); keep = (act == 1) | (nxt >= 0)
    done = out[o, 1] > 0; keep &= done
    return f, act, -np.clip(c, 0, 60) / SCALE, nxt, keep, r['cost']

def train(name, rounds=12, per=12, seed=0):
    S = SET[name]; rng = np.random.default_rng(seed); torch.manual_seed(seed)
    d = pd.read_parquet('data/orders.parquet', columns=['lead', 'leg', 'leg_d']); lf = legfit(d, pd.read_parquet('data/droplegs.parquet')); del d
    net, tgt = mlp(), mlp(); tgt.load_state_dict(net.state_dict()); opt = torch.optim.Adam(net.parameters(), 1e-3); buf = []; best = (1e9, None); hist = []
    val = [(z, dt, float(np.mean(S['stretch'])), su, S['cap']) for z, dt in [(2, 20221018), (1, 20221019), (3, 20221020), (8, 20221021)] for su in (S['supply'][0] + .1, S['supply'][1] - .1)]
    with Pool(2, init, (lf,)) as pool:
        for r in range(rounds):
            t = time.time(); eps = max(.5 * .8 ** r, .05) if r else 1.0; w = pack(net)
            jobs = [(int(rng.choice(ZONES)), int(rng.choice(TRAIN)), rng.uniform(*S['stretch']), rng.uniform(*S['supply']), S['cap'], w, eps, int(rng.integers(1e6))) for _ in range(per)]
            for e in pool.imap_unordered(episode, jobs): buf.append(e[:5])
            buf = buf[-5 * per:]; off = np.cumsum([0] + [len(x[1]) for x in buf]); m = off[-1]
            X = torch.from_numpy(np.concatenate([x[0] for x in buf])); A = torch.from_numpy(np.concatenate([x[1] for x in buf]).astype(np.int64)); C = torch.from_numpy(np.concatenate([x[2] for x in buf]).astype(np.float32))
            nx_ = torch.from_numpy(np.concatenate([np.where(x[3] >= 0, x[3] + o, 0) for x, o in zip(buf, off)]).astype(np.int64)); K = torch.nonzero(torch.from_numpy(np.concatenate([x[4] for x in buf]))).squeeze(1)
            lam = max(.95 * .85 ** r, .2)                       # early rounds trust observed outcomes, later rounds the learned values
            for it in range(8):
                with torch.no_grad():
                    V = tgt(X).gather(1, net(X).argmax(1, keepdim=True)).squeeze(1); y = torch.where(A == 1, C, V[nx_])
                    for _ in range(32): y = torch.where(A == 1, C, (1 - lam) * V[nx_] + lam * y[nx_])
                ix = K[torch.randperm(len(K))[:400000]]
                for i in range(0, len(ix), 1024):
                    j = ix[i:i + 1024]; q = net(X[j]).gather(1, A[j, None]).squeeze(1); loss = nn.functional.mse_loss(q, y[j]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step()
                tgt.load_state_dict(net.state_dict())
            if r == rounds // 2: 
                for g in opt.param_groups: g['lr'] = 3e-4
            w = pack(net); v = np.mean([x[5] for x in pool.map(episode, [(z, dt, st, su, cap, w, 0.0, sd) for z, dt, st, su, cap in val for sd in (99, 98)], chunksize=1)])
            hist.append(v); print(f'{name} s{seed} round {r} eps {eps:.2f} rows {m:,} loss {loss.item():.4f} validation cost {v:.3f} ({time.time()-t:.0f}s)', flush=True)
            if v < best[0]: best = (v, w)
    np.save(f'data/policy_{name}_{seed}.npy', best[1]); np.save(f'data/hist_{name}_{seed}.npy', hist); return best[0]
if __name__ == '__main__':
    train(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
