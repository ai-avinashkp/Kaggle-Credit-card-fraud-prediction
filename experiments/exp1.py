# Round-2 quick experiments: reuse Cells 1-3 of the main script, then compare shallow XGB variants on GPU
import os, sys, io, contextlib
src = open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'src', 's6e11_fraud.py'), encoding='utf-8').read().split('# %% Cell 4')[0]
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)
FEAT = BASE + FE + FREQ
def q(name, params, cols=FEAT, rounds=20000):
    run_cv(name, xgb_fp(params, rounds), cols, verbose=False)
base = dict(subsample=0.8, colsample_bytree=0.7, min_child_weight=10, reg_lambda=2)
q('e_d1_raw',  dict(base, learning_rate=0.1, max_depth=1), BASE)
q('e_d1_fe',   dict(base, learning_rate=0.1, max_depth=1))
q('e_d2_raw',  dict(base, learning_rate=0.05, max_depth=2), BASE)
q('e_d2_fe',   dict(base, learning_rate=0.05, max_depth=2))
q('e_d3_fe',   dict(base, learning_rate=0.05, max_depth=3))
q('e_d2_lr02', dict(base, learning_rate=0.02, max_depth=2))
