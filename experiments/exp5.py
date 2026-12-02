# value-level TE variants: all numeric cols, + digits, + combos
import io, contextlib, sys
src = open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'src', 's6e11_fraud.py'), encoding='utf-8').read().split('# %% Cell 4')[0]
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)
FEAT = BASE + FE + FREQ
DIG = []
for c in ['amount_usd', 'hours_since_last_txn', 'distance_from_home_km', 'account_balance_usd', 'velocity_score', 'merchant_risk_score']:
    v = np.round(ALL[c].values * 100).astype(np.int64)
    for k in range(7):
        d = (v // 10**k) % 10
        if d[tr_mask].std() == 0: continue
        n = f'dig_{c}_{k}'; X[n] = d[tr_mask]; Xt[n] = d[te_mask]; DIG.append(n)
V6 = ['amount_usd', 'hours_since_last_txn', 'distance_from_home_km', 'account_balance_usd', 'velocity_score', 'merchant_risk_score']
def setC(cols, extra=None):
    global C, Ct
    C = pd.DataFrame({f'v_{c}': ALL.loc[tr_mask, c].astype(str).values for c in cols})
    Ct = pd.DataFrame({f'v_{c}': ALL.loc[te_mask, c].astype(str).values for c in cols})
    if extra is not None:
        for n, s in extra.items():
            C[n] = s[tr_mask]; Ct[n] = s[te_mask]
base = dict(subsample=0.8, colsample_bytree=0.7, min_child_weight=10, reg_lambda=2, learning_rate=0.05, max_depth=2)
which = sys.argv[1]
if which == 'allnum':
    setC(NUM); run_cv('x_valte_allnum', xgb_fp(base, 20000), FEAT, use_te=True, verbose=False)
elif which == 'dig':
    setC(V6); run_cv('x_valte_dig', xgb_fp(base, 20000), FEAT + DIG, use_te=True, verbose=False)
elif which == 'pairs':
    # value x key-categorical pairs
    ex = {}
    for c in V6:
        for k in ['auth_method', 'merchant_category', 'cvv_retry_count']:
            ex[f'p_{c}_{k}'] = (ALL[c].astype(str) + '_' + ALL[k].astype(str)).values
    setC(V6, ex); run_cv('x_valte_pairs', xgb_fp(base, 20000), FEAT, use_te=True, verbose=False)
