import io, contextlib
src = open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'src', 's6e11_fraud.py'), encoding='utf-8').read().split('# %% Cell 4')[0]
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)
FEAT = BASE + FE + FREQ
# --- digit keys: individual digits of each numeric value (synthetic-data artefacts) ---
DIG = []
for c in ['amount_usd', 'hours_since_last_txn', 'distance_from_home_km', 'account_balance_usd', 'velocity_score', 'merchant_risk_score']:
    v = np.round(ALL[c].values * 100).astype(np.int64)
    for k in range(7):
        n = f'dig_{c}_{k}'; ALL[n] = (v // 10**k) % 10; DIG.append(n)
for c in DIG:
    X[c] = ALL.loc[tr_mask, c].values; Xt[c] = ALL.loc[te_mask, c].values
# --- low-cardinality numerics as categorical ---
NCAT = []
for c in ['cvv_retry_count', 'prior_disputes', 'txn_count_last_24h', 'time_of_day_hour', 'day_of_week', 'card_age_months', 'customer_age']:
    n = f'c_{c}'; cat = pd.Categorical(ALL[c]); X[n] = cat[tr_mask]; Xt[n] = cat[te_mask]; NCAT.append(n)
base = dict(subsample=0.8, colsample_bytree=0.7, min_child_weight=10, reg_lambda=2, learning_rate=0.05, max_depth=2)
for name, cols in [('e_d2_dig', FEAT + DIG), ('e_d2_ncat', FEAT + NCAT), ('e_d2_raw_ncat', BASE + NCAT)]:
    run_cv(name, xgb_fp(base, 20000), cols, verbose=False)
# 10-fold on the best-known config
folds[:] = list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y)); N_FOLDS = 10
run_cv('e_d2_10fold', xgb_fp(base, 20000), FEAT, verbose=False)
