# in-fold target encoding of raw numeric VALUES (value-level artefacts), with and without digits
import io, contextlib
src = open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'src', 's6e11_fraud.py'), encoding='utf-8').read().split('# %% Cell 4')[0]
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)
FEAT = BASE + FE + FREQ
VCOLS = ['amount_usd', 'hours_since_last_txn', 'distance_from_home_km', 'account_balance_usd', 'velocity_score', 'merchant_risk_score']
C = pd.DataFrame({f'v_{c}': ALL.loc[tr_mask, c].astype(str).values for c in VCOLS})
Ct = pd.DataFrame({f'v_{c}': ALL.loc[te_mask, c].astype(str).values for c in VCOLS})
base = dict(subsample=0.8, colsample_bytree=0.7, min_child_weight=10, reg_lambda=2, learning_rate=0.05, max_depth=2)
run_cv('x_valte', xgb_fp(base, 20000), FEAT, use_te=True, verbose=False)
