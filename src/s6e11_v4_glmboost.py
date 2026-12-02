# v4 members: GLM-boost (LightGBM init_score / XGBoost base_margin from an in-fold GLM's logit) + residual MLP.
# Reuses Cells 1-3 of s6e11_v3.py (data, 96 keys, nested bincount target encoding). Same 5 folds (seed 42).
# run: COMP_DIR=data/comp INPUT_DIR=inputs OUT_DIR=work_v4 python s6e11_v4_glmboost.py
import os, io, contextlib
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's6e11_v3.py'), encoding='utf-8').read()
exec(src.split('# %% Cell 4')[0])
import torch
from sklearn.preprocessing import OneHotEncoder

SEED_PLAN = [(42, 0), (137, 1), (2026, 2), (7, 3), (99, 4)]
def done(name):
    return (PRED / f'{name}_oof.npy').exists() and (PRED / f'{name}_full.npy').exists()
def save(name, oof, test_pred):
    np.save(PRED / f'{name}_oof.npy', oof); np.save(PRED / f'{name}_full.npy', test_pred)
    print(f'==> {name}: CV {roc_auc_score(y, oof):.5f} | folds ' +
          ' '.join(f'{roc_auc_score(y[b], oof[b]):.5f}' for _, b in FOLDS), flush=True)

KCNT = np.column_stack([np.bincount(CODES[:, j])[CODES[:, j]] for j in range(CODES.shape[1])]).astype(np.float32)
GLM_BASE = np.hstack([full[FLAGS].to_numpy(np.float32),
                      OneHotEncoder(dtype=np.float32, sparse_output=False).fit_transform(full[CATS].astype(str))])
NUM_ONLY = NUMF.drop(columns=CATS).to_numpy(np.float32)       # numeric tree-frame columns for the MLP
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

def glm(Ea, rows_a, outs):
    """GLM on standardized TE logits + flags + one-hot cats; returns logits on the fit rows and on each (E, rows)."""
    sc = StandardScaler().fit(lg(Ea))
    D = lambda E, r: np.hstack([sc.transform(lg(E)), GLM_BASE[r]])
    m = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver='newton-cholesky').fit(D(Ea, rows_a), y[rows_a] if rows_a.max() < NTR else None)
    return m.decision_function(D(Ea, rows_a)), [m.decision_function(D(E, r)) for E, r in outs]

def tree_view(rows, E):
    base = NUM_TR.iloc[rows] if rows.max() < NTR else NUM_TE.iloc[rows - NTR]
    return pd.concat([base.reset_index(drop=True), pd.DataFrame(E, columns=TE_NAMES),
                      pd.DataFrame(KCNT[rows], columns=[f'n_{c}' for c in ENC_COLS])], axis=1)

class ResMLP:
    def __init__(self, seed, hidden=256, drop=0.2):
        self.seed, self.h, self.drop = seed, hidden, drop
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    def _x(self, rows, E, fit=False):
        X = np.hstack([NUM_ONLY[rows], lg(E), np.log1p(KCNT[rows])]).astype(np.float64)
        X = np.sign(X) * np.log1p(np.abs(X))
        if fit:
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        return torch.tensor(((X - self.mu) / self.sd).astype(np.float32), device=self.dev)
    def margin(self, rows, E, z):
        self.net.eval(); X = self._x(rows, E); out = []
        with torch.no_grad():
            for i in range(0, len(X), 65536):
                out.append(self.net(X[i:i + 65536]).squeeze(1).cpu().numpy())
        return z + np.concatenate(out)
    def fit(self, rows, E, yy, z, epochs=None, val=None):
        torch.manual_seed(self.seed)
        A = self._x(rows, E, fit=True); Y = torch.tensor(yy, dtype=torch.float32, device=self.dev)
        Z = torch.tensor(z, dtype=torch.float32, device=self.dev)
        nn = torch.nn
        self.net = nn.Sequential(nn.Linear(A.shape[1], self.h), nn.SiLU(), nn.Dropout(self.drop),
                                 nn.Linear(self.h, self.h), nn.SiLU(), nn.Dropout(self.drop), nn.Linear(self.h, 1)).to(self.dev)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01); self.net[-1].bias.zero_()        # start at the GLM
        opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss(); g = torch.Generator(device=self.dev).manual_seed(self.seed)
        best, best_ep, state, bad = -1, 0, None, 0
        for ep in range(epochs or 40):
            self.net.train(); perm = torch.randperm(len(A), device=self.dev, generator=g)
            for i in range(0, len(A), 4096):
                j = perm[i:i + 4096]; opt.zero_grad()
                lossf(self.net(A[j]).squeeze(1) + Z[j], Y[j]).backward(); opt.step()
            if epochs is None:
                vr, vE, vy, vz = val
                a_ = roc_auc_score(vy, self.margin(vr, vE, vz))
                if a_ > best:
                    best, best_ep, bad = a_, ep + 1, 0; state = {k: v.clone() for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 3:
                        break
        if epochs is None:
            self.net.load_state_dict(state)
        return best_ep if epochs is None else epochs

GB_LGB = dict(learning_rate=LR, num_leaves=4, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.5, reg_lambda=1.0, n_jobs=NJ, verbose=-1)
GB_XGB = dict(learning_rate=LR, max_depth=2, min_child_weight=5, subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0,
              tree_method='hist', eval_metric='auc', enable_categorical=True, max_cat_to_onehot=1, n_jobs=NJ,
              device='cuda' if GPU else 'cpu')

def run_glmboost_seed(i, kinds=('gblgb', 'gbxgb', 'gbmlp')):
    s, ts = SEED_PLAN[i]
    todo = [k for k in kinds if not done(f'{k}__s{i}')]
    if not todo:
        return
    oof = {k: np.zeros(NTR) for k in todo + ['glm']}; its = {k: [] for k in todo}; t0 = time.time()
    for f, (a, b) in enumerate(FOLDS):
        inner, app = encode(a, b, [20.0], ts); Ea, Eb = inner[20.0], app[20.0]
        za, (zb,) = glm(Ea, a, [(Eb, b)]); oof['glm'][b] = zb
        Xa, Xb = tree_view(a, Ea), tree_view(b, Eb)
        for k in todo:
            if k == 'gblgb':
                m = lgb.LGBMClassifier(**GB_LGB, n_estimators=MAXT, random_state=s)
                m.fit(Xa, y[a], init_score=za, eval_set=[(Xb, y[b])], eval_init_score=[zb], eval_metric='auc',
                      callbacks=[lgb.early_stopping(ES, verbose=False)])
                it = m.best_iteration_; oof[k][b] = zb + m.predict(Xb, raw_score=True, num_iteration=it)
            elif k == 'gbxgb':
                m = xgb.XGBClassifier(**GB_XGB, n_estimators=MAXT, random_state=s, early_stopping_rounds=ES)
                m.fit(Xa, y[a], base_margin=za, eval_set=[(Xb, y[b])], base_margin_eval_set=[zb], verbose=False)
                it = m.best_iteration + 1; oof[k][b] = m.predict(Xb, base_margin=zb, output_margin=True, iteration_range=(0, it))
            else:
                m = ResMLP(s); it = m.fit(a, Ea, y[a], za, val=(b, Eb, y[b], zb)); oof[k][b] = m.margin(b, Eb, zb)
            its[k].append(it)
            print(f'  [{k}__s{i}] fold {f}: GLM {roc_auc_score(y[b], zb):.5f} -> {roc_auc_score(y[b], oof[k][b]):.5f} | {it} | {time.time()-t0:.0f}s', flush=True)
            del m
        del inner, app, Xa, Xb; gc.collect(); torch.cuda.empty_cache()
    print(f'  GLM alone (seed {i}): {roc_auc_score(y, oof["glm"]):.5f}', flush=True)
    inner, app = encode(np.arange(NTR), TEST_IDX, [20.0], ts); Ea, Et = inner[20.0], app[20.0]
    all_ = np.arange(NTR)
    za, (zt,) = glm(Ea, all_, [(Et, TEST_IDX)])
    Xa, Xt_ = tree_view(all_, Ea), tree_view(TEST_IDX, Et)
    for k in todo:
        n = max(1, int(round(np.mean(its[k]) * REFIT_MULT)))
        if k == 'gblgb':
            m = lgb.LGBMClassifier(**GB_LGB, n_estimators=n, random_state=s).fit(Xa, y, init_score=za)
            pt = zt + m.predict(Xt_, raw_score=True)
        elif k == 'gbxgb':
            m = xgb.XGBClassifier(**GB_XGB, n_estimators=n, random_state=s).fit(Xa, y, base_margin=za, verbose=False)
            pt = m.predict(Xt_, base_margin=zt, output_margin=True)
        else:
            m = ResMLP(s); m.fit(all_, Ea, y, za, epochs=max(1, int(round(np.mean(its[k]))))); pt = m.margin(TEST_IDX, Et, zt)
        save(f'{k}__s{i}', oof[k], pt.astype(np.float64)); del m
    del inner, app, Xa, Xt_; gc.collect(); torch.cuda.empty_cache()

N_GB = int(os.environ.get('N_GB_SEEDS', 3 if not QUICK else 1))
T0 = time.time()
for i in range(N_GB):
    run_glmboost_seed(i)
    print(f'--- glm-boost seed {i} done, {(time.time()-T0)/60:.1f} min', flush=True)
for k in ('gblgb', 'gbxgb', 'gbmlp'):
    parts = [f'{k}__s{i}' for i in range(N_GB) if done(f'{k}__s{i}')]
    if parts and not done(f'{k}_bag'):
        # bags are rank means of logits -> average ranks to be scale-free
        save(f'{k}_bag', np.mean([rankdata(np.load(PRED / f'{p}_oof.npy')) / NTR for p in parts], 0),
             np.mean([rankdata(np.load(PRED / f'{p}_full.npy')) / NTE for p in parts], 0))
