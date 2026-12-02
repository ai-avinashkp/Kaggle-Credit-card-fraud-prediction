# %% [markdown]
# # Playground S6E11 - v3: key target-encoding + encoding-seed bags + full refit + joint GLM + pooled nested blend
# Ideas (re-implemented) from public S6E11 work: the synthetic generator leaves a fingerprint in the digits
# of every number, so each row is described by ~96 categorical "keys" that are target-encoded in-fold:
#   * value keys   : every exact value of every column
#   * digit-trie   : per decimal column -> int part, frac part, floor(x/10), floor(10x), len|lead1, len|lead2
#   * token keys   : per decimal column -> GPT-2 tokens of the number as written in the CSV
# Models are very shallow trees + a joint sparse GLM; test predictions come from a full-data refit.
# Folds = StratifiedKFold(5, shuffle=True, random_state=42) so public OOF banks with the same folds can be pooled.

# %% Cell 1 - config & data
import os, gc, time, json, shutil, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
import lightgbm as lgb
import xgboost as xgb
warnings.filterwarnings('ignore')

COMP = Path(os.environ.get('COMP_DIR', '/kaggle/input/competitions/playground-series-s6e11'))
INP = Path(os.environ.get('INPUT_DIR', '/kaggle/input'))
OUT = Path(os.environ.get('OUT_DIR', '/kaggle/working'))
PRED = OUT / 'preds'; PRED.mkdir(parents=True, exist_ok=True)
QUICK = os.environ.get('QUICK') == '1'
SEED, NF, TARGET = 42, 5, 'is_fraud'
GPU = shutil.which('nvidia-smi') is not None
NJ = max(1, (os.cpu_count() or 2) - 1)
LR = 0.10 if QUICK else 0.03
ES = 50 if QUICK else 300
MAXT = 600 if QUICK else 25000
REFIT_MULT = 1.25
N_SEEDS = 2 if QUICK else 5
print(f'GPU={GPU} NJ={NJ} QUICK={QUICK} OUT={OUT}')

CATS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
FLAGS = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn', 'ip_country_mismatch',
         'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
NUMS = ['amount_usd', 'hours_since_last_txn', 'txn_count_last_24h', 'distance_from_home_km', 'card_age_months',
        'customer_age', 'account_balance_usd', 'cvv_retry_count', 'velocity_score', 'time_of_day_hour',
        'day_of_week', 'merchant_risk_score', 'prior_disputes']
FEATS = NUMS + FLAGS + CATS
DEC = {'amount_usd': 2, 'account_balance_usd': 2, 'hours_since_last_txn': 2, 'distance_from_home_km': 2,
       'velocity_score': 1, 'merchant_risk_score': 1}
FLOATS = list(DEC)

tr = pd.read_csv(COMP / 'train.csv'); te = pd.read_csv(COMP / 'test.csv')
tr_txt = pd.read_csv(COMP / 'train.csv', dtype=str, usecols=FLOATS)
te_txt = pd.read_csv(COMP / 'test.csv', dtype=str, usecols=FLOATS)
if QUICK:
    keep = tr.sample(60000, random_state=0).index
    tr, tr_txt = tr.loc[keep].reset_index(drop=True), tr_txt.loc[keep].reset_index(drop=True)
og_path = next(iter(sorted(INP.glob('**/credit_card_fraud_2026.csv'))), None)
og = pd.read_csv(og_path) if og_path else None

B = {'true': 1, 'false': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0}
for d in [tr, te] + ([og] if og is not None else []):
    for c in FLAGS:
        d[c] = d[c].astype(str).str.strip().str.lower().map(B).fillna(0).astype('int8')
y = tr[TARGET].astype(float).astype(int).to_numpy()
NTR, NTE = len(tr), len(te)
for c in CATS:
    cats = sorted(set(tr[c].astype(str)) | set(te[c].astype(str)))
    tr[c] = pd.Categorical(tr[c].astype(str), categories=cats); te[c] = pd.Categorical(te[c].astype(str), categories=cats)
full = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
full_txt = pd.concat([tr_txt, te_txt], ignore_index=True)
FOLDS = list(StratifiedKFold(NF, shuffle=True, random_state=SEED).split(np.zeros(NTR), y))
TEST_IDX = np.arange(NTR, NTR + NTE)
print(f'train {tr.shape} test {te.shape} original {None if og is None else og.shape} fraud {y.mean():.4%}')

# %% Cell 2 - keys -> integer codes, tree frame
def get_tokenizer():
    from tokenizers import Tokenizer
    local = sorted(INP.glob('**/gpt2-tokenizer.json')) + sorted(INP.glob('**/tokenizer.json'))
    tk = Tokenizer.from_file(str(local[0])) if local else Tokenizer.from_pretrained('gpt2')
    return lambda s: tk.encode(' ' + s).tokens
TOK = get_tokenizer()
print('1269.35 ->', [t.replace('0120', '_') for t in TOK('1269.35')])

def mapped(series, fn):
    u = series.unique()
    return series.map(dict(zip(u, [fn(v) for v in u])))

KEYS = {}
for c, k in DEC.items():
    s = mapped(full[c], lambda v: f'{v:.{k}f}')
    ip, fp = s.str.split('.').str[0], s.str.split('.').str[1]
    L = ip.str.len().astype(str)
    KEYS[f'int_{c}'], KEYS[f'frac_{c}'] = ip, fp
    KEYS[f'ten_{c}'] = np.floor(full[c] / 10.0).astype('int64')
    KEYS[f'dec_{c}'] = np.floor(full[c] * 10.0 + 1e-6).astype('int64')
    KEYS[f'l1_{c}'], KEYS[f'l2_{c}'] = L + '|' + ip.str[:1], L + '|' + ip.str[:2]
for c in FLOATS:
    t = mapped(full_txt[c], TOK); n = t.str.len().astype(str)
    KEYS[f'{c}__tok0'] = t.str[0]; KEYS[f'{c}__tok1'] = t.str[1].fillna('')
    KEYS[f'{c}__toklast'] = t.str[-1]; KEYS[f'{c}__ntok'] = n; KEYS[f'{c}__tok0n'] = t.str[0] + '|' + n
    KEYS[f'{c}__intpart'] = t.map(lambda p: ''.join(p[:p.index('.')]) if '.' in p else ''.join(p))
KEY_NAMES = list(KEYS)
ENC_COLS = FEATS + KEY_NAMES
CODES = np.column_stack([pd.factorize(full[c].astype(str) if c in CATS else full[c])[0] for c in FEATS]
                        + [pd.factorize(KEYS[c])[0] for c in KEY_NAMES]).astype(np.int32)
NCODE = CODES.max(0) + 1
TE_NAMES = ['te_' + c for c in ENC_COLS]
del KEYS, full_txt, tr_txt, te_txt; gc.collect()

NUMF = full.copy()
for c in FLOATS:
    ref = pd.concat([full[c], og[c]]) if og is not None else full[c]
    NUMF[f'cnt_{c}'] = full[c].map(ref.value_counts()).to_numpy(np.float32)
    si = np.round(full[c].to_numpy() * 10 ** DEC[c]).astype(np.int64)
    NUMF[f'frac_{c}'] = (si % 10 ** DEC[c]).astype(np.int16)
    NUMF[f'd1_{c}'] = ((si // 10 ** (DEC[c] - 1)) % 10).astype(np.int8)
    if DEC[c] == 2:
        NUMF[f'd2_{c}'] = (si % 10).astype(np.int8)
NUM_TR, NUM_TE = NUMF.iloc[:NTR].reset_index(drop=True), NUMF.iloc[NTR:].reset_index(drop=True)
print(f'{len(ENC_COLS)} keys | tree frame {NUMF.shape[1]} cols')

# %% Cell 3 - fast nested target encoding (bincount); returns encodings for several smoothings at once
def te_block(fit, app, smooths, prior):
    out = {s: np.empty((len(app), len(ENC_COLS)), np.float32) for s in smooths}
    yf = y[fit]
    for j in range(len(ENC_COLS)):
        kf, ka = CODES[fit, j], CODES[app, j]
        sm = np.bincount(kf, weights=yf, minlength=NCODE[j])[ka]
        n = np.bincount(kf, minlength=NCODE[j])[ka]
        for s in smooths:
            out[s][:, j] = (sm + prior * s) / (n + s)
    return out

def encode(tr_idx, app_idx, smooths, teseed):
    """train rows: out-of-fold encodings from an inner 5-fold split; app rows: from all tr_idx."""
    prior = float(y[tr_idx].mean())
    inner = {s: np.empty((len(tr_idx), len(ENC_COLS)), np.float32) for s in smooths}
    for a, b in StratifiedKFold(5, shuffle=True, random_state=teseed).split(tr_idx, y[tr_idx]):
        blk = te_block(tr_idx[a], tr_idx[b], smooths, prior)
        for s in smooths:
            inner[s][b] = blk[s]
    return inner, te_block(tr_idx, app_idx, smooths, prior)

def frame(base, enc):
    return pd.concat([base.reset_index(drop=True), pd.DataFrame(enc, columns=TE_NAMES)], axis=1) if enc is not None else base.reset_index(drop=True)

# %% Cell 4 - tree members, trained fold by fold (all members of one encoding seed share the encodings)
LGB_P = dict(learning_rate=LR, num_leaves=4, min_child_samples=100, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.5, reg_lambda=1.0, n_jobs=NJ, verbose=-1)
XGB_P = dict(learning_rate=LR, max_depth=2, min_child_weight=5, subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0,
             tree_method='hist', eval_metric='auc', n_jobs=NJ, enable_categorical=True, max_cat_to_onehot=1,
             device='cuda' if GPU else 'cpu')
XGB_L4 = dict(max_depth=0, grow_policy='lossguide', max_leaves=4)
MEMBERS = {  # name: (kind, smoothing, extra params)
    'xgb_d2': ('xgb', 20.0, {}),
    'xgb_l4': ('xgb', 20.0, XGB_L4),
    'lgb_l4': ('lgb', 20.0, {}),
    'lgb_s100': ('lgb', 100.0, {}),
}
SEEDS_PER = {'xgb_d2': N_SEEDS, 'xgb_l4': N_SEEDS, 'lgb_l4': min(3, N_SEEDS), 'lgb_s100': min(2, N_SEEDS)}
SEED_PLAN = [(42, 0), (137, 1), (2026, 2), (7, 3), (99, 4)]

def fit(kind, n, seed, Xa, ya, Xb=None, yb=None, **over):
    if kind == 'lgb':
        m = lgb.LGBMClassifier(**{**LGB_P, **over}, n_estimators=n, random_state=seed)
        if Xb is None:
            return m.fit(Xa, ya), n
        m.fit(Xa, ya, eval_set=[(Xb, yb)], eval_metric='auc', callbacks=[lgb.early_stopping(ES, verbose=False)])
        return m, m.best_iteration_
    m = xgb.XGBClassifier(**{**XGB_P, **over}, n_estimators=n, random_state=seed,
                          **({} if Xb is None else {'early_stopping_rounds': ES}))
    if Xb is None:
        return m.fit(Xa, ya, verbose=False), n
    m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return m, m.best_iteration + 1

def done(name):
    return (PRED / f'{name}_oof.npy').exists() and (PRED / f'{name}_full.npy').exists()

def save(name, oof, test_pred):
    np.save(PRED / f'{name}_oof.npy', oof); np.save(PRED / f'{name}_full.npy', test_pred)
    print(f'==> {name}: CV {roc_auc_score(y, oof):.5f} | folds ' +
          ' '.join(f'{roc_auc_score(y[b], oof[b]):.5f}' for _, b in FOLDS), flush=True)

def run_seed(i):
    s, ts = SEED_PLAN[i]
    todo = [m for m in MEMBERS if i < SEEDS_PER[m] and not done(f'{m}__s{i}')]
    if not todo:
        return
    smooths = sorted({MEMBERS[m][1] for m in todo})
    oof = {m: np.zeros(NTR) for m in todo}; its = {m: [] for m in todo}; t0 = time.time()
    for f, (a, b) in enumerate(FOLDS):
        inner, app = encode(a, b, smooths, ts)
        for m in todo:
            kind, sm, over = MEMBERS[m]
            mdl, it = fit(kind, MAXT, s, frame(NUM_TR.iloc[a], inner[sm]), y[a], frame(NUM_TR.iloc[b], app[sm]), y[b], **over)
            oof[m][b] = mdl.predict_proba(frame(NUM_TR.iloc[b], app[sm]))[:, 1]; its[m].append(it)
            print(f'  [{m}__s{i}] fold {f}: {roc_auc_score(y[b], oof[m][b]):.5f} | {it} trees | {time.time()-t0:.0f}s', flush=True)
            del mdl
        del inner, app; gc.collect()
    inner, app = encode(np.arange(NTR), TEST_IDX, smooths, ts)        # full-data refit
    for m in todo:
        kind, sm, over = MEMBERS[m]
        n = int(round(np.mean(its[m]) * REFIT_MULT))
        mdl, _ = fit(kind, n, s, frame(NUM_TR, inner[sm]), y, **over)
        save(f'{m}__s{i}', oof[m], mdl.predict_proba(frame(NUM_TE, app[sm]))[:, 1].astype(np.float64))
        del mdl
    del inner, app; gc.collect()

def run_raw():   # LightGBM on the tree frame only, no target encodings (a different view)
    if done('lgb_raw'):
        return
    oof, its = np.zeros(NTR), []
    for f, (a, b) in enumerate(FOLDS):
        mdl, it = fit('lgb', MAXT, SEED, NUM_TR.iloc[a], y[a], NUM_TR.iloc[b], y[b])
        oof[b] = mdl.predict_proba(NUM_TR.iloc[b])[:, 1]; its.append(it)
    mdl, _ = fit('lgb', int(round(np.mean(its) * REFIT_MULT)), SEED, NUM_TR, y)
    save('lgb_raw', oof, mdl.predict_proba(NUM_TE)[:, 1].astype(np.float64))

def bag(fam):
    parts = [f'{fam}__s{i}' for i in range(SEEDS_PER[fam]) if done(f'{fam}__s{i}')]
    if parts and not done(f'{fam}_bag'):
        save(f'{fam}_bag', np.mean([np.load(PRED / f'{p}_oof.npy') for p in parts], 0),
             np.mean([np.load(PRED / f'{p}_full.npy') for p in parts], 0))

T0 = time.time()
for i in range(N_SEEDS):
    run_seed(i)
    print(f'--- seed {i} done, {(time.time()-T0)/60:.1f} min', flush=True)
for fam in MEMBERS:
    bag(fam)
run_raw()

# %% Cell 5 - joint sparse GLM: one-hot of every value and key + splines + TE logits, one L2 penalty
def logit(p, eps=1e-7):
    p = np.clip(p, eps, 1 - eps); return np.log(p / (1 - p))

def run_glm(name='glm_joint', C=0.01, smooth=20.0, teseed=0):
    if done(name):
        return
    t0 = time.time()
    num = full[NUMS].astype(float).copy()
    for c in ('amount_usd', 'account_balance_usd', 'hours_since_last_txn'):
        num[c] = np.log1p(num[c].clip(lower=0))
    Z = StandardScaler().fit_transform(num)
    base = sparse.hstack([sparse.csr_matrix(Z.astype(np.float32)), sparse.csr_matrix(full[FLAGS].to_numpy(np.float32)),
                          OneHotEncoder(handle_unknown='ignore', dtype=np.float32).fit_transform(full[CATS].astype(str)),
                          sparse.csr_matrix(SplineTransformer(n_knots=8, degree=3, knots='quantile').fit_transform(Z).astype(np.float32)),
                          OneHotEncoder(handle_unknown='ignore', min_frequency=5, dtype=np.float32).fit_transform(CODES[:, :len(NUMS)]),
                          OneHotEncoder(handle_unknown='ignore', min_frequency=5, dtype=np.float32).fit_transform(CODES[:, len(FEATS):])]).tocsr()
    BT, BE = base[:NTR], base[NTR:]; del base, Z; gc.collect()
    def design(M, E, sc):
        return sparse.hstack([M, sparse.csr_matrix(sc.transform(logit(E)).astype(np.float32))]).tocsr()
    oof = np.zeros(NTR)
    for f, (a, b) in enumerate(FOLDS):
        inner, app = encode(a, b, [smooth], teseed)
        sc = StandardScaler().fit(logit(inner[smooth]))
        m = LogisticRegression(C=C, max_iter=3000, tol=1e-6).fit(design(BT[a], inner[smooth], sc), y[a])
        oof[b] = m.predict_proba(design(BT[b], app[smooth], sc))[:, 1]
        print(f'  [{name}] fold {f}: {roc_auc_score(y[b], oof[b]):.5f} ({time.time()-t0:.0f}s)', flush=True)
        del inner, app, m; gc.collect()
    inner, app = encode(np.arange(NTR), TEST_IDX, [smooth], teseed)
    sc = StandardScaler().fit(logit(inner[smooth]))
    m = LogisticRegression(C=C, max_iter=3000, tol=1e-6).fit(design(BT, inner[smooth], sc), y)
    pred = np.concatenate([m.predict_proba(design(BE[i:i+100000], app[smooth][i:i+100000], sc))[:, 1] for i in range(0, NTE, 100000)])
    save(name, oof, pred)
run_glm()

# %% Cell 6 - pool own members + public OOF banks (same folds), nested-CV blend selection
SELF = [f'{m}_bag' for m in MEMBERS] + ['lgb_raw', 'glm_joint']
POOL_O, POOL_T = {}, {}
for n in SELF:
    if done(n):
        POOL_O[n], POOL_T[n] = np.load(PRED / f'{n}_oof.npy'), np.load(PRED / f'{n}_full.npy')
EXTRA = sorted(Path(p) for p in os.environ.get('EXTRA_PREDS', '').split(os.pathsep) if p)   # e.g. earlier runs of this script
R = {k: rankdata(v) for k, v in POOL_O.items()}
dupes = []
def add_ext(name, o, t):
    o, t = np.asarray(o, float).ravel(), np.asarray(t, float).ravel()
    if len(o) != NTR or len(t) != NTE or not (np.isfinite(o).all() and np.isfinite(t).all()):
        return
    ro = rankdata(o)
    for k, rv in R.items():
        if np.corrcoef(ro, rv)[0, 1] >= 0.99995:
            dupes.append(f'{name}={k}'); return
    POOL_O[name], POOL_T[name], R[name] = o, t, ro
if INP.exists():
    for p in sorted(INP.rglob('*.npy')):
        if PRED in p.parents:
            continue
        bn, d = p.name, p.parent
        if bn.endswith('_oof.npy'):
            base, cands = bn[:-8], [f'{bn[:-8]}_full.npy', f'{bn[:-8]}_test.npy']
        elif bn.startswith('oof_'):
            base, cands = bn[4:-4], [f'full_{bn[4:]}', f'test_{bn[4:]}']
        else:
            continue
        t = next((d / c for c in cands if (d / c).exists()), None)
        if t is not None:
            add_ext(f'ext:{d.name[:12]}:{base}', np.load(p, allow_pickle=False), np.load(t, allow_pickle=False))
auc = {k: roc_auc_score(y, v) for k, v in POOL_O.items()}
print(f'{len(POOL_O)} members ({len(dupes)} duplicates dropped)')
print(pd.Series(auc).sort_values(ascending=False).round(5).to_string())

thr = max(auc.values()) - 0.006
names = sorted([k for k in POOL_O if auc[k] >= thr], key=lambda k: -auc[k])
O = np.column_stack([rankdata(POOL_O[k]) / NTR for k in names])
T = np.column_stack([rankdata(POOL_T[k]) / NTE for k in names])

def fast_auc(s, yy):
    r = np.empty(len(s)); r[np.argsort(s, kind='mergesort')] = np.arange(1, len(s) + 1)
    n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
def hill(O, yy, iters=80):
    sc0 = [fast_auc(O[:, i], yy) for i in range(O.shape[1])]
    w = np.zeros(O.shape[1]); w[int(np.argmax(sc0))] = 1; cur_s, cur = O @ w, max(sc0)
    for _ in range(iters):
        sc, i = max((fast_auc(cur_s + O[:, i], yy), i) for i in range(O.shape[1]))
        if sc <= cur + 1e-7:
            break
        w[i] += 1; cur_s = cur_s + O[:, i]; cur = sc
    return w / w.sum()
def top4(O, yy):
    w = np.zeros(O.shape[1]); w[np.argsort([-fast_auc(O[:, i], yy) for i in range(O.shape[1])])[:4]] = 1
    return w / w.sum()
r01 = lambda v: rankdata(v) / len(v)

K = ['mean', 'hill', 'stack', 'stack_c01', 'mix', 'mix01', 'top4']
cv = {k: np.zeros(NTR) for k in K}
for a, b in FOLDS:
    La, Lb = logit(O[a], 1e-6), logit(O[b], 1e-6)
    hb = O[b] @ hill(O[a], y[a])
    s1 = LogisticRegression(C=1.0, max_iter=3000).fit(La, y[a]).decision_function(Lb)
    s2 = LogisticRegression(C=0.01, max_iter=3000).fit(La, y[a]).decision_function(Lb)
    cv['mean'][b], cv['hill'][b], cv['stack'][b], cv['stack_c01'][b] = O[b].mean(1), hb, s1, s2
    cv['mix'][b], cv['mix01'][b] = r01(hb) + r01(s1), r01(hb) + r01(s2)
    cv['top4'][b] = O[b] @ top4(O[a], y[a])
board = pd.Series({k: roc_auc_score(y, v) for k, v in cv.items()})
board[f'single:{names[0]}'] = auc[names[0]]
board = board.sort_values(ascending=False)
print('nested-CV blend board:\n' + board.round(6).to_string())

L, LT = logit(O, 1e-6), logit(T, 1e-6)
w = hill(O, y)
st1 = LogisticRegression(C=1.0, max_iter=3000).fit(L, y); st2 = LogisticRegression(C=0.01, max_iter=3000).fit(L, y)
final = {'mean': T.mean(1), 'hill': T @ w, 'stack': st1.decision_function(LT), 'stack_c01': st2.decision_function(LT),
         'top4': T @ top4(O, y), f'single:{names[0]}': T[:, 0]}
final['mix'] = r01(final['hill']) + r01(final['stack']); final['mix01'] = r01(final['hill']) + r01(final['stack_c01'])
print('hill weights:', {n: round(float(v), 3) for n, v in zip(names, w) if v > 0})
for k, p in final.items():
    pd.DataFrame({'id': te['id'].values, TARGET: r01(p)}).to_csv(OUT / f"submission_{k.replace(':', '_')}.csv", index=False)
best = board.index[0]
pd.DataFrame({'id': te['id'].values, TARGET: r01(final[best])}).to_csv(OUT / 'submission.csv', index=False)
json.dump({'members': {n: auc[n] for n in names}, 'board': board.to_dict(), 'best': best}, open(OUT / 'summary.json', 'w'), indent=1)
print(f'submission.csv <- {best} (nested CV {board[best]:.6f}) | total {(time.time()-T0)/60:.0f} min')
