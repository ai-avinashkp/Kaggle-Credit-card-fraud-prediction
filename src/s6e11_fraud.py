# %% [markdown]
# # Playground S6E11 - Predicting Credit Card Fraud (ROC AUC)
# GBDT ensemble (LightGBM + XGBoost + CatBoost + binned LogReg) with:
# - optional ORIGINAL dataset ("Credit Card Fraud Detection 2026") -> appended rows + target-mapping features
# - numeric-as-categorical frequency encoding over train+test
# - in-fold target encoding of categorical combos
# - automatic greedy ablation that only keeps tricks that improve CV
# - rank-based hill-climbing / stacking ensemble

# %% Cell 1 - setup & load
import os, glob, gc, time, shutil, warnings
import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder
warnings.filterwarnings('ignore')

FAST = os.environ.get('FAST', '0') == '1'          # smoke-test mode (local only)
DATA_DIR = os.environ.get('DATA_DIR', '/kaggle/input')
OUT_DIR = os.environ.get('OUT_DIR', '/kaggle/working')
SEED, N_FOLDS, TARGET = 42, 5, 'is_fraud'
GPU = shutil.which('nvidia-smi') is not None
print('GPU available:', GPU, '| FAST:', FAST)

sub_path = glob.glob(f'{DATA_DIR}/**/sample_submission.csv', recursive=True)[0]
COMP_DIR = os.path.dirname(sub_path)
train = pd.read_csv(f'{COMP_DIR}/train.csv')
test = pd.read_csv(f'{COMP_DIR}/test.csv')
sub = pd.read_csv(sub_path)
print('competition dir:', COMP_DIR, '| train', train.shape, '| test', test.shape)

# ---- look for the original dataset: attached inputs first, then download via kagglehub ----
def find_orig(root):
    for p in glob.glob(f'{root}/**/*.csv', recursive=True):
        if os.path.dirname(p) == COMP_DIR:
            continue
        try:
            head = pd.read_csv(p, nrows=5)
        except Exception:
            continue
        print('  checking', p, '| cols:', list(head.columns)[:8], '...')
        if TARGET in head.columns and 'velocity_score' in head.columns:
            return p
    return None

orig = None
orig_path = find_orig(DATA_DIR)
if orig_path is None:
    try:
        import kagglehub   # needs Settings -> Internet ON
        for slug in ['uditjain13/credit-card-fraud-detection-2026',
                     'mohankrishnathalla/credit-card-fraud-detection-dataset-2026']:
            try:
                d = kagglehub.dataset_download(slug)
                print('downloaded', slug, '->', d)
                orig_path = find_orig(d)
                if orig_path:
                    break
            except Exception as e:
                print('  download failed for', slug, ':', repr(e)[:200])
    except ImportError:
        print('kagglehub not available')
if orig_path:
    orig = pd.read_csv(orig_path)
    print('ORIGINAL dataset found:', orig_path, orig.shape)
else:
    print('ORIGINAL dataset NOT found - continuing without it')

CAT = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
BIN = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn', 'ip_country_mismatch',
       'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
NUM = [c for c in test.columns if c not in CAT + BIN + ['id']]
BASE = NUM + CAT + BIN

if orig is not None:
    missing = [c for c in BASE if c not in orig.columns]
    if missing:
        print('original is missing columns', missing, '-> not used')
        orig = None
    else:
        orig = orig[BASE + [TARGET]].dropna(subset=[TARGET]).reset_index(drop=True)

def to01(s):
    m = {'true': 1, 'false': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0, 'yes': 1, 'no': 0}
    return s.astype(str).str.strip().str.lower().map(m).astype('float32')

frames = [train.assign(_src=0), test.assign(_src=1)]
if orig is not None:
    frames.append(orig.assign(_src=2))
ALL = pd.concat(frames, ignore_index=True)
for c in BIN + [TARGET]:
    ALL[c] = to01(ALL[c]).fillna(0) if c in BIN else ALL[c].astype('float32')
for c in CAT:
    ALL[c] = ALL[c].astype(str).str.strip()

tr_mask, te_mask, or_mask = (ALL._src == 0).values, (ALL._src == 1).values, (ALL._src == 2).values
y = ALL.loc[tr_mask, TARGET].values.astype(int)
y_orig = ALL.loc[or_mask, TARGET].values.astype(int) if orig is not None else None
print(f'train fraud rate {y.mean():.4%}' + (f' | original fraud rate {y_orig.mean():.4%}' if orig is not None else ''))

print('\n--- nunique (train) ---')
print(ALL.loc[tr_mask, BASE].nunique().to_string())
print('\n--- fraud rate by category ---')
for c in CAT + ['cvv_retry_count', 'prior_disputes']:
    g = ALL.loc[tr_mask].groupby(c)[TARGET].agg(['mean', 'size']).sort_values('mean', ascending=False)
    print(f'\n{c}:\n' + g.head(12).to_string())

# %% Cell 2 - feature engineering
A = ALL
A['risk_flags'] = A[BIN].sum(1)
A['amt_log'] = np.log1p(A.amount_usd)
A['bal_log'] = np.log1p(A.account_balance_usd)
A['amt_to_bal'] = A.amount_usd / (A.account_balance_usd + 1)
A['amt_cents'] = (np.round(A.amount_usd * 100) % 100).astype(int)
A['amt_round'] = (A.amt_cents == 0).astype(int)
A['night'] = A.time_of_day_hour.isin([0, 1, 2, 3, 4, 5]).astype(int)
A['txn_per_hour'] = A.txn_count_last_24h / (A.hours_since_last_txn + 0.1)
A['dist_log'] = np.log1p(A.distance_from_home_km)
A['vel_x_cvv'] = A.velocity_score * (A.cvv_retry_count + 1)
A['risk_x_new'] = A.merchant_risk_score * (1 + A.is_new_merchant)
A['age_minus_card'] = A.customer_age * 12 - A.card_age_months
FE = ['risk_flags', 'amt_log', 'bal_log', 'amt_to_bal', 'amt_cents', 'amt_round', 'night',
      'txn_per_hour', 'dist_log', 'vel_x_cvv', 'risk_x_new', 'age_minus_card']

# frequency encoding (numeric-as-categorical trick), computed on train+test only
FREQ = []
tt = A.loc[tr_mask | te_mask]
for c in NUM + CAT:
    vc = tt[c].value_counts()
    A[f'freq_{c}'] = A[c].map(vc).fillna(0).astype('float32')
    FREQ.append(f'freq_{c}')

# original-data target mapping: smoothed P(fraud | value) computed on ORIGINAL only (no leak)
OTE = []
if orig is not None:
    O = A.loc[or_mask]
    prior, m = y_orig.mean(), 20
    for c in NUM + CAT:
        g = O.groupby(c)[TARGET].agg(['sum', 'count'])
        if g.shape[0] > 0.5 * len(O):   # (almost) unique per row -> useless mapping
            continue
        te = (g['sum'] + m * prior) / (g['count'] + m)
        A[f'ote_{c}'] = A[c].map(te).astype('float32')
        OTE.append(f'ote_{c}')
    print('original target-mapping features:', len(OTE))

# categorical columns -> pandas category with a shared vocabulary (train/test/orig consistent)
for c in CAT:
    A[c] = pd.Categorical(A[c])

# string combos for in-fold target encoding
COMBO_SRC = CAT + ['cvv_retry_count', 'prior_disputes', 'txn_count_last_24h', 'time_of_day_hour']
combo = pd.DataFrame(index=A.index)
for a, b in combinations(COMBO_SRC, 2):
    combo[f'{a}__{b}'] = A[a].astype(str) + '_' + A[b].astype(str)
combo['all_bin'] = (A[BIN].astype(int).values * (2 ** np.arange(len(BIN)))).sum(1).astype(str)
combo['auth_bin'] = A['auth_method'].astype(str) + '_' + combo['all_bin']
print('combo TE columns:', combo.shape[1])

X_all = A[BASE + FE + FREQ + OTE].copy()
X, Xt = X_all[tr_mask].reset_index(drop=True), X_all[te_mask].reset_index(drop=True)
Xo = X_all[or_mask].reset_index(drop=True) if orig is not None else None
C, Ct = combo[tr_mask].reset_index(drop=True), combo[te_mask].reset_index(drop=True)
Co = combo[or_mask].reset_index(drop=True) if orig is not None else None
folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y))
print('X', X.shape, 'Xt', Xt.shape, 'Xo', None if Xo is None else Xo.shape)

# %% Cell 3 - generic CV runner + models
import lightgbm as lgb
import xgboost as xgb

def make_fold(tr, va, cols, use_orig, use_te, seed):
    Xtr, ytr = X.loc[tr, cols], y[tr]
    Xva, Xte = X.loc[va, cols], Xt[cols]
    if use_orig and Xo is not None:
        Xtr = pd.concat([Xtr, Xo[cols]], ignore_index=True)
        ytr = np.concatenate([ytr, y_orig])
    else:
        Xtr = Xtr.reset_index(drop=True)
    if use_te:
        Ctr = C.loc[tr]
        if use_orig and Co is not None:
            Ctr = pd.concat([Ctr, Co], ignore_index=True)
        enc = TargetEncoder(target_type='binary', cv=5, shuffle=True, random_state=seed)
        names = [f'te_{c}' for c in C.columns]
        t_tr = enc.fit_transform(Ctr.reset_index(drop=True), ytr)
        t_va, t_te = enc.transform(C.loc[va]), enc.transform(Ct)
        Xtr = pd.concat([Xtr, pd.DataFrame(t_tr, columns=names)], axis=1)
        Xva = pd.concat([Xva.reset_index(drop=True), pd.DataFrame(t_va, columns=names)], axis=1)
        Xte = pd.concat([Xte.reset_index(drop=True), pd.DataFrame(t_te, columns=names)], axis=1)
    return Xtr, ytr, Xva.reset_index(drop=True), Xte.reset_index(drop=True)

def run_cv(name, fit_predict, cols, use_orig=False, use_te=False, seeds=(SEED,), verbose=True):
    t0 = time.time()
    oof, pred = np.zeros(len(X)), np.zeros(len(Xt))
    for s in seeds:
        for k, (tr, va) in enumerate(folds):
            Xtr, ytr, Xva, Xte = make_fold(tr, va, cols, use_orig, use_te, s)
            pva, pte = fit_predict(Xtr, ytr, Xva, y[va], Xte, s)
            oof[va] += rankdata(pva) / len(pva) / len(seeds)
            pred += rankdata(pte) / len(pte) / (len(seeds) * N_FOLDS)
            if verbose:
                print(f'  {name} seed{s} fold{k}: {roc_auc_score(y[va], pva):.5f}')
    auc = roc_auc_score(y, oof)
    print(f'>>> {name}: OOF AUC {auc:.5f}  ({(time.time()-t0)/60:.1f} min)')
    np.save(f'{OUT_DIR}/oof_{name}.npy', oof); np.save(f'{OUT_DIR}/test_{name}.npy', pred)
    return auc, oof, pred

def lgb_fp(params, rounds):
    def fp(Xtr, ytr, Xva, yva, Xte, seed):
        p = dict(objective='binary', metric='auc', verbosity=-1, seed=seed, n_jobs=-1, **params)
        dtr = lgb.Dataset(Xtr, ytr)
        dva = lgb.Dataset(Xva, yva, reference=dtr)
        m = lgb.train(p, dtr, rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        return m.predict(Xva, num_iteration=m.best_iteration), m.predict(Xte, num_iteration=m.best_iteration)
    return fp

def xgb_fp(params, rounds):
    def fp(Xtr, ytr, Xva, yva, Xte, seed):
        m = xgb.XGBClassifier(n_estimators=rounds, eval_metric='auc', early_stopping_rounds=300,
                              tree_method='hist', device='cuda' if GPU else 'cpu',
                              enable_categorical=True, max_cat_to_onehot=1,
                              random_state=seed, n_jobs=-1, **params)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
    return fp

LGB_FAST = dict(learning_rate=0.1, num_leaves=15, min_child_samples=100, feature_fraction=0.6,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=5)

# %% Cell 4 - greedy ablation: keep each trick only if fast-LGB CV improves
cols, use_orig, use_te = list(BASE), False, False
best, _, _ = run_cv('abl_base', lgb_fp(LGB_FAST, 2000), cols, verbose=False)
trials = [('fe+freq', dict(cols=BASE + FE + FREQ))]
if orig is not None:
    trials += [('orig_te', dict(add=OTE)), ('orig_rows', dict(use_orig=True))]
trials += [('fold_te', dict(use_te=True))]
for tag, t in trials:
    c2 = t.get('cols', cols + t.get('add', []))
    o2, te2 = t.get('use_orig', use_orig), t.get('use_te', use_te)
    auc, _, _ = run_cv(f'abl_{tag}', lgb_fp(LGB_FAST, 2000), c2, o2, te2, verbose=False)
    keep = auc > best + 0.0001
    print(f'    {tag}: {auc:.5f} vs {best:.5f} -> {"KEEP" if keep else "drop"}')
    if keep:
        best, cols, use_orig, use_te = auc, c2, o2, te2
CFG = dict(cols=cols, use_orig=use_orig, use_te=use_te)
print('\nCHOSEN CONFIG: n_cols', len(cols), '| use_orig', use_orig, '| use_te', use_te, '| fast AUC', round(best, 5))

# %% Cell 5 - final models
results = {}
SEEDS = (SEED,) if FAST else (42, 7, 2024)

LGB_P = dict(learning_rate=0.02, num_leaves=15, max_depth=6, min_child_samples=150,
             feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
             lambda_l1=1, lambda_l2=10, min_gain_to_split=0.0, cat_smooth=20)
results['lgb'] = run_cv('lgb', lgb_fp(LGB_P, 300 if FAST else 20000), **CFG, seeds=SEEDS)

LGB_P2 = dict(learning_rate=0.02, num_leaves=63, max_depth=-1, min_child_samples=400,
              feature_fraction=0.35, bagging_fraction=0.7, bagging_freq=1,
              lambda_l2=30, extra_trees=True)
results['lgb_deep'] = run_cv('lgb_deep', lgb_fp(LGB_P2, 300 if FAST else 20000), **CFG, seeds=SEEDS[:2])

XGB_P = dict(learning_rate=0.02, max_depth=4, min_child_weight=5, subsample=0.8,
             colsample_bytree=0.5, reg_lambda=5, reg_alpha=1, gamma=0.0)
results['xgb'] = run_cv('xgb', xgb_fp(XGB_P, 300 if FAST else 20000), **CFG, seeds=SEEDS)

XGB_P2 = dict(learning_rate=0.03, max_depth=2, min_child_weight=10, subsample=0.8,
              colsample_bytree=0.7, reg_lambda=2)
results['xgb_d2'] = run_cv('xgb_d2', xgb_fp(XGB_P2, 300 if FAST else 30000), **CFG, seeds=SEEDS[:1])

# %% Cell 6 - CatBoost (native categoricals + integer columns as categoricals)
try:
    from catboost import CatBoostClassifier
    CB_CAT_EXTRA = ['cvv_retry_count', 'prior_disputes', 'txn_count_last_24h', 'time_of_day_hour',
                    'day_of_week', 'card_age_months', 'customer_age']
    def cb_fp(Xtr, ytr, Xva, yva, Xte, seed):
        def prep(d):
            d = d.copy()
            for c in CAT:
                d[c] = d[c].astype(str)
            for c in CB_CAT_EXTRA:
                d[f'cat_{c}'] = d[c].astype(int).astype(str)
            return d
        Xtr, Xva, Xte = prep(Xtr), prep(Xva), prep(Xte)
        cats = CAT + [f'cat_{c}' for c in CB_CAT_EXTRA]
        m = CatBoostClassifier(iterations=300 if FAST else 20000, learning_rate=0.04, depth=6,
                               l2_leaf_reg=5, eval_metric='AUC', od_type='Iter', od_wait=400,
                               random_seed=seed, task_type='GPU' if GPU else 'CPU',
                               border_count=254, verbose=0, metric_period=50, cat_features=cats)
        m.fit(Xtr, ytr, eval_set=(Xva, yva), use_best_model=True)
        return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
    results['cat'] = run_cv('cat', cb_fp, **CFG, seeds=SEEDS[:2])
except ImportError:
    print('catboost not installed - skipped')

# %% Cell 7 - logistic regression on binned / one-hot features (diversity for the blend)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, KBinsDiscretizer, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

def lr_fp(Xtr, ytr, Xva, yva, Xte, seed):
    num = [c for c in Xtr.columns if c not in CAT + BIN]
    med = Xtr[num].median()
    Xtr, Xva, Xte = [d.fillna(med) for d in (Xtr, Xva, Xte)]
    ct = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), CAT),
        ('bins', KBinsDiscretizer(n_bins=24, encode='onehot', strategy='quantile', subsample=200000), num),
        ('sc', StandardScaler(), num),
        ('bin', 'passthrough', BIN)])
    m = make_pipeline(ct, LogisticRegression(C=0.3, max_iter=2000))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
results['lr'] = run_cv('lr', lr_fp, **CFG)

# %% Cell 8 - ensemble: rank hill-climbing vs logistic stacking, write submission
names = list(results)
O = np.column_stack([results[n][1] for n in names])
T = np.column_stack([results[n][2] for n in names])
print('\nindividual OOF AUC:')
for n in names:
    print(f'  {n:10s} {results[n][0]:.5f}')
print('correlation of OOF ranks:\n', pd.DataFrame(O, columns=names).corr().round(3))

# Caruana hill climbing (with replacement) on rank-normalised OOF
w = np.zeros(len(names)); i0 = int(np.argmax([results[n][0] for n in names])); w[i0] = 1
cur = roc_auc_score(y, O @ w)
for it in range(200):
    cand = [roc_auc_score(y, O @ (w + np.eye(len(names))[j])) for j in range(len(names))]
    j = int(np.argmax(cand))
    if cand[j] <= cur + 1e-6:
        break
    w[j] += 1; cur = cand[j]
w_hc = w / w.sum()
print('hill-climb weights:', dict(zip(names, w_hc.round(3))), '| OOF AUC', round(cur, 5))

# logistic stacking with its own CV (honest estimate)
L = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
st_oof = np.zeros(len(y))
for tr, va in folds:
    st = LogisticRegression(C=1.0, max_iter=1000).fit(L(O[tr]), y[tr])
    st_oof[va] = st.predict_proba(L(O[va]))[:, 1]
st_auc = roc_auc_score(y, st_oof)
print('stacking OOF AUC', round(st_auc, 5))

if st_auc > cur:
    st = LogisticRegression(C=1.0, max_iter=1000).fit(L(O), y)
    final = st.predict_proba(L(T))[:, 1]; print('USING stacking; coefs', dict(zip(names, st.coef_[0].round(3))))
else:
    final = T @ w_hc; print('USING hill-climb blend')
final = rankdata(final) / len(final)   # AUC only needs order
sub = pd.DataFrame({'id': test['id'].values, TARGET: final})
sub.to_csv(f'{OUT_DIR}/submission.csv', index=False)
print(sub.head(), sub.shape)
