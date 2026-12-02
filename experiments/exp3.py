import io, contextlib
src = open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'src', 's6e11_fraud.py'), encoding='utf-8').read().split('# %% Cell 4')[0]
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)
FEAT = BASE + FE + FREQ
DIG = {}
for c in NUM:
    v = np.round(ALL[c].values * 100).astype(np.int64)
    DIG[c] = []
    for k in range(8):
        n = f'dig_{c}_{k}'; d = (v // 10**k) % 10
        if d[tr_mask].std() == 0: continue
        X[n] = d[tr_mask]; Xt[n] = d[te_mask]; DIG[c].append(n)
base = dict(subsample=0.8, colsample_bytree=0.7, min_child_weight=10, reg_lambda=2, learning_rate=0.05, max_depth=2)
# single-column digit ablation
ref, _, _ = run_cv('x_ref', xgb_fp(base, 20000), FEAT, verbose=False)
gain = {}
for c in NUM:
    if not DIG[c]: continue
    a, _, _ = run_cv(f'x_dig_{c}', xgb_fp(base, 20000), FEAT + DIG[c], verbose=False)
    gain[c] = a - ref
print('\nDIGIT GAIN PER COLUMN:'); [print(f'  {c:25s} {g:+.5f}') for c, g in sorted(gain.items(), key=lambda t: -t[1])]
