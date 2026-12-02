# Pool every OOF/test member (own runs + public banks, same StratifiedKFold(5, shuffle, 42) folds),
# drop duplicates/weak members, choose the blend by nested CV, write submissions.
# run: COMP_DIR=data/comp INPUT_DIR=inputs OWN_DIRS=work_v3/preds OUT_DIR=work_pool python pool_blend.py
import os, re, glob, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

T0 = time.time()
log = lambda *a: print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)
COMP = Path(os.environ.get('COMP_DIR', 'data/comp')); INP = Path(os.environ.get('INPUT_DIR', 'inputs'))
OUT = Path(os.environ.get('OUT_DIR', 'work_pool')); OUT.mkdir(parents=True, exist_ok=True)
OWN = [Path(p) for p in os.environ.get('OWN_DIRS', 'work_v3/preds').split(os.pathsep) if p]
SKIP_DIRS = set(os.environ.get('SKIP_DIRS', 'artifacts_old').split(','))
MAX_MEMBERS = int(os.environ.get('MAX_MEMBERS', 60))

tr = pd.read_csv(COMP / 'train.csv', usecols=['id', 'is_fraud']); te = pd.read_csv(COMP / 'test.csv', usecols=['id'])
y = tr['is_fraud'].astype(float).astype(int).values; NTR, NTE = len(tr), len(te)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
FID = np.zeros(NTR, int)
for k, (_, b) in enumerate(FOLDS):
    FID[b] = k

M = {}      # name -> (oof, test, test_kind)
def add(name, o, t, kind):
    o, t = np.asarray(o, np.float64).ravel(), np.asarray(t, np.float64).ravel()
    if len(o) != NTR or len(t) != NTE or not (np.isfinite(o).all() and np.isfinite(t).all()):
        return
    if name not in M:
        M[name] = (o, t, kind)

def scan_npy(d, tag):
    files = {p.name: p for p in d.glob('*.npy')}
    for fn, p in sorted(files.items()):
        if fn.startswith('oof_'):
            base = fn[4:-4]; cands = [('full', f'full_{base}.npy'), ('test', f'test_{base}.npy')]
        elif fn.endswith('_oof.npy'):
            base = fn[:-8]; cands = [('full', f'{base}_full.npy'), ('test', f'{base}_test.npy')]
        else:
            continue
        for kind, c in cands:
            if c in files:
                add(f'{tag}:{base}', np.load(p, allow_pickle=False), np.load(files[c], allow_pickle=False), kind); break

for d in OWN:
    scan_npy(d, 'own')
for d in sorted({p.parent for p in INP.rglob('*.npy')}):
    if any(s in d.parts for s in SKIP_DIRS):
        continue
    tag = d.name if d.name not in ('preds', 'oof', 'output') else d.parent.name
    # target-first GPT-2 style: oof.npy / test.npy / fold_ids.npy
    if (d / 'oof.npy').exists() and (d / 'test.npy').exists():
        fid = np.load(d / 'fold_ids.npy') if (d / 'fold_ids.npy').exists() else None
        same = fid is not None and len(fid) == NTR and all(len(set(fid[b])) == 1 for _, b in FOLDS)
        log(f'{d.name}: oof/test pair, same folds: {same}')
        if same:
            add(f'{tag[:14]}:main', np.load(d / 'oof.npy'), np.load(d / 'test.npy'), 'test')
    scan_npy(d, tag[:14])
for p in sorted(INP.rglob('pair_oof_*.csv')):              # id-keyed CSV pairs
    t = p.with_name(p.name.replace('pair_oof_', 'pair_test_'))
    if t.exists():
        o = pd.read_csv(p).set_index('id').reindex(tr['id'])['is_fraud'].values
        tt = pd.read_csv(t).set_index('id').reindex(te['id'])['is_fraud'].values
        add(f'{p.parent.name[:14]}:{p.stem[9:]}', o, tt, 'test')
for p in sorted(INP.rglob('*.npz')):
    if any(s in p.parts for s in SKIP_DIRS):
        continue
    z = np.load(p, allow_pickle=False)
    if 'folds' in z.files and len(z['folds']) == NTR and not all(len(set(z['folds'][b])) == 1 for _, b in FOLDS):
        log(f'{p.name}: different folds -> skipped'); continue
    if 'ids_train' in z.files and not (z['ids_train'] == tr['id'].values).all():
        log(f'{p.name}: row order differs -> skipped'); continue
    if 'oof' in z.files and z['oof'].ndim == 2 and 'test' in z.files and z['test'].ndim == 2:   # multi-member bank
        man = p.parent / 'pool_manifest.json'
        nm = json.load(open(man))['names'] if man.exists() else [f'm{j}' for j in range(z['oof'].shape[1])]
        for j, n in enumerate(nm):
            add(f'{p.parent.name[:14]}:{n}', z['oof'][:, j], z['test'][:, j], 'test')
        continue
    ko = [k for k in z.files if 'oof' in k.lower() and z[k].ndim == 1 and len(z[k]) == NTR]
    for k in ko:
        for alt in (k.replace('oof', 'full'), k.replace('oof', 'test'), 'test', 'full', 'test_pred', 'test_preds'):
            if alt in z.files and z[alt].ndim == 1 and len(z[alt]) == NTE:
                add(f'{p.parent.name[:14]}:{p.stem}:{k}', z[k], z[alt], 'test'); break
log(f'{len(M)} members loaded')
# "test bag": averaged test predictions of several full refits, published separately for the strongest members
for d in sorted({p.parent for p in INP.rglob('*_testbag_full.npy')}):
    for src, dst in (('gb_testbag_full.npy', 'gb_bag5'), ('gbn_w512_testbag_full.npy', 'gbn_bag5_w512'),
                     ('gbn_w128_testbag_full.npy', 'gbn_bag5_w128')):
        for n in [k for k in M if k.endswith(':' + dst)]:
            if (d / src).exists():
                t = np.load(d / src, allow_pickle=False).ravel()
                if len(t) == NTE:
                    M[n] = (M[n][0], t, 'full'); log(f'test bag -> {n}')

# --- clean: AUC sanity, duplicates, weak members, cap
names = list(M)
# single-seed copies already averaged into an attached bag add nothing but noise to the stacker
def bag_of(n):
    for pat, rep in ((r'__s\d+$', '_bag'), (r':gb_s\d$', ':gb_bag5'), (r':gb_s\d$', ':gb_bag10')):
        if re.search(pat, n):
            b = re.sub(pat, rep, n)
            if b in M or any(k.endswith(b.split(':', 1)[1]) for k in M if k != n and 'bag' in k):
                return True
    return False
seeds = [n for n in names if bag_of(n)]
names = [n for n in names if n not in seeds]
log(f'{len(seeds)} single-seed copies dropped')
auc = {n: roc_auc_score(y, M[n][0]) for n in names}
bad = [n for n in names if auc[n] > 0.9535 or auc[n] < 0.5]          # leaky or broken
for n in bad:
    log('dropped (suspicious AUC)', n, round(auc[n], 5)); names.remove(n)
names.sort(key=lambda n: -auc[n])
best_auc = auc[names[0]]
names = [n for n in names if auc[n] >= best_auc - 0.006]
R = {}
keep = []
for n in names:
    r = rankdata(M[n][0]) / NTR
    if any(np.corrcoef(r, R[k])[0, 1] >= 0.99995 for k in keep):
        continue
    R[n] = r; keep.append(n)
log(f'{len(keep)} unique members within 0.006 of the best ({best_auc:.5f})')
own_keep = [n for n in keep if n.startswith('own:')]
keep = keep[:MAX_MEMBERS] + [n for n in own_keep if n not in keep[:MAX_MEMBERS]]
print(pd.Series({n: auc[n] for n in keep}).round(5).to_string(), flush=True)
O = np.column_stack([R[n] for n in keep]); T = np.column_stack([rankdata(M[n][1]) / NTE for n in keep])

def fast_auc(s, yy, bins=1 << 20):
    lo, hi = s.min(), s.max()
    b = ((s - lo) * ((bins - 1) / (hi - lo + 1e-12))).astype(np.int64)
    pos = np.bincount(b, weights=yy, minlength=bins); neg = np.bincount(b, minlength=bins) - pos
    return float((pos * (np.cumsum(neg) - neg)).sum() + 0.5 * (pos * neg).sum()) / (pos.sum() * neg.sum())
def hill(O, yy, iters=100):
    sc0 = [fast_auc(O[:, i], yy) for i in range(O.shape[1])]
    w = np.zeros(O.shape[1]); w[int(np.argmax(sc0))] = 1; s = O @ w; cur = max(sc0)
    for _ in range(iters):
        sc, i = max((fast_auc(s + O[:, i], yy), i) for i in range(O.shape[1]))
        if sc <= cur + 1e-7:
            break
        w[i] += 1; s = s + O[:, i]; cur = sc
    return w / w.sum()
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
r01 = lambda v: rankdata(v) / len(v)
STACK_C = [float(c) for c in os.environ.get('STACK_C', '1,0.01,0.03,0.1').split(',')]
def combine(h, S, mean):
    out = {'mean': mean, 'hill': h}
    for c, s in S.items():
        out[f'stack_c{c:g}'] = s; out[f'mix_c{c:g}'] = r01(h) + r01(s)
    out['mix3'] = r01(h) + r01(S[1.0]) + r01(S[0.01]) if 1.0 in S and 0.01 in S else out['hill']
    return out

def run(cols, tag):
    Oc, Tc = O[:, cols], T[:, cols]; nm = [keep[c] for c in cols]
    cv = None
    for a, b in FOLDS:
        h = Oc[b] @ hill(Oc[a], y[a])
        S = {c: LogisticRegression(C=c, max_iter=3000).fit(logit(Oc[a]), y[a]).decision_function(logit(Oc[b])) for c in STACK_C}
        parts = combine(h, S, Oc[b].mean(1))
        cv = cv or {k: np.zeros(NTR) for k in parts}
        for k, v in parts.items():
            cv[k][b] = v
    scores = {k: roc_auc_score(y, v) for k, v in cv.items()}
    w = hill(Oc, y)
    S = {c: LogisticRegression(C=c, max_iter=3000).fit(logit(Oc), y).decision_function(logit(Tc)) for c in STACK_C}
    preds = combine(Tc @ w, S, Tc.mean(1))
    log(f'[{tag}] {len(cols)} members | nested CV ' + ' '.join(f'{k}={v:.6f}' for k, v in sorted(scores.items(), key=lambda t: -t[1])))
    log(f'[{tag}] hill weights: ' + str({n: round(float(x), 3) for n, x in zip(nm, w) if x > 0}))
    for k, p in preds.items():
        pd.DataFrame({'id': te['id'], 'is_fraud': r01(p)}).to_csv(OUT / f'submission_{tag}_{k}.csv', index=False)
    return scores, preds

res = {}
res['all'] = run(list(range(len(keep))), 'all')
full_cols = [i for i, n in enumerate(keep) if M[n][2] == 'full']          # members with full-data refit test preds
if len(full_cols) >= 3:
    res['refit'] = run(full_cols, 'refit')
board = {f'{t}_{k}': v for t, (s, _) in res.items() for k, v in s.items()}
best = max(board, key=board.get)
t, k = best.split('_', 1)
pd.DataFrame({'id': te['id'], 'is_fraud': r01(res[t][1][k])}).to_csv(OUT / 'submission.csv', index=False)
json.dump({'members': {n: auc[n] for n in keep}, 'board': board, 'best': best}, open(OUT / 'summary.json', 'w'), indent=1)
log(f'BEST {best} nested CV {board[best]:.6f} -> submission.csv')
