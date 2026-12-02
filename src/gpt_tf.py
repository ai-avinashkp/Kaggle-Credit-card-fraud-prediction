# GPT-2 "target-first" generative classifier (method: Chris Deotte, S6E10 1st place; S6E11 port idea: M. Kawamata).
# Each row -> text "is_fraud is True, <col> is <value as written in the CSV>, ...<eos>" with a random column order.
# Fine-tune GPT-2 with the plain causal-LM loss; score = log p(text | True) - log p(text | False) (+ prior).
# Own implementation. Usage:
#   python gpt_tf.py bench                      # speed check
#   python gpt_tf.py fold <k> [epochs] [frac]   # train fold k, write OOF + test log-odds
import os, sys, time, math
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

COMP = os.environ.get('COMP_DIR', 'data/comp'); OUT = os.environ.get('OUT_DIR', 'work_gpt'); os.makedirs(OUT, exist_ok=True)
MODEL = os.environ.get('GPT_MODEL', 'gpt2')
N_ORDERS = int(os.environ.get('N_ORDERS', 2)); BS = int(os.environ.get('BS', 32)); LR = float(os.environ.get('LR', 5e-5))
dev = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True

tr = pd.read_csv(f'{COMP}/train.csv', dtype=str, keep_default_na=False)
te = pd.read_csv(f'{COMP}/test.csv', dtype=str, keep_default_na=False)
FEATS = [c for c in te.columns if c != 'id']
y = tr['is_fraud'].astype(float).astype(int).values
NTR, NTE = len(tr), len(te)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
tok = AutoTokenizer.from_pretrained(MODEL)
EOS = tok.eos_token_id
PFX = {1: tok.encode('is_fraud is True,'), 0: tok.encode('is_fraud is False,')}
assert len(PFX[1]) == len(PFX[0])
NP = len(PFX[1])

# pre-tokenise every cell " <col> is <value>" once (unique values only) -> row = prefix + cells in some order + eos
def cell_ids(df):
    """per column: (int32 code per row, list of token lists per code) -> compact"""
    out = []
    for c in FEATS:
        codes, uniq = pd.factorize(df[c])
        out.append((codes.astype(np.int32), [tok.encode(f' {c} is {v},') for v in uniq]))
    return out

def make_seq(cells, i, order, label):
    s = list(PFX[label])
    for k, j in enumerate(order):
        codes, toks = cells[j]
        t = toks[codes[i]]
        s.extend(t[:-1] if k == len(order) - 1 else t)     # last cell: drop the trailing comma
    s.append(EOS)
    return s

def batches_train(cells, rows, labels, epoch_seed):
    rng = np.random.default_rng(epoch_seed)
    perm = rng.permutation(len(rows))
    for i in range(0, len(perm), BS):
        idx = perm[i:i + BS]
        seqs = [make_seq(cells, rows[k], rng.permutation(len(FEATS)), labels[k]) for k in idx]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), EOS, dtype=torch.long); tgt = torch.full((len(seqs), L), -100, dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = torch.tensor(s); tgt[r, :len(s)] = torch.tensor(s)
        yield ids, tgt

def train(model, cells, rows, labels, epochs, log_every=500):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    steps = epochs * math.ceil(len(rows) / BS); step = 0; t0 = time.time(); ntok = 0
    model.train()
    for ep in range(epochs):
        for ids, tgt in batches_train(cells, rows, labels, 1000 + ep):
            ids, tgt = ids.to(dev), tgt.to(dev)
            for g in opt.param_groups:
                g['lr'] = LR * max(0.0, (steps - step) / steps)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(ids).logits
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                                     tgt[:, 1:].reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            step += 1; ntok += int((tgt != -100).sum())
            if step % log_every == 0:
                el = time.time() - t0
                print(f'  step {step}/{steps} loss {loss.item():.4f} | {ntok/el:,.0f} tok/s | eta {(steps-step)*el/step/60:.0f} min', flush=True)
            if os.environ.get('MAX_STEPS') and step >= int(os.environ['MAX_STEPS']):
                return

@torch.no_grad()
def score(model, cells, rows, seed, chunk=256, block=8192):
    """log-odds per row: logsumexp over orders of log p(body|True) - same for False. Streams blocks of rows."""
    from scipy.special import logsumexp
    model.eval(); rng = np.random.default_rng(seed)
    lp = np.zeros((len(rows), 2, N_ORDERS)); t0 = time.time()
    for r0 in range(0, len(rows), block):
        seqs = []
        for r in range(r0, min(r0 + block, len(rows))):
            for o in range(N_ORDERS):
                order = rng.permutation(len(FEATS))                     # same order under both labels
                for li, lab in enumerate((1, 0)):
                    seqs.append((r, li, o, make_seq(cells, rows[r], order, lab)))
        seqs.sort(key=lambda t: len(t[3]))                              # group by length -> little padding
        for i in range(0, len(seqs), chunk):
            ks = seqs[i:i + chunk]; L = max(len(k[3]) for k in ks)
            ids = torch.full((len(ks), L), EOS, dtype=torch.long); mask = torch.zeros((len(ks), L), dtype=torch.bool)
            for r, k in enumerate(ks):
                ids[r, :len(k[3])] = torch.tensor(k[3]); mask[r, NP:len(k[3])] = True
            ids, mask = ids.to(dev, non_blocking=True), mask.to(dev, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(ids).logits
            logp = torch.log_softmax(logits[:, :-1].float(), -1).gather(2, ids[:, 1:, None])[..., 0]
            tot = (logp * mask[:, 1:]).sum(1).double().cpu().numpy()
            for r, k in enumerate(ks):
                lp[k[0], k[1], k[2]] = tot[r]
        if (r0 // block) % 5 == 0:
            print(f'  scored {min(r0 + block, len(rows))}/{len(rows)} rows ({time.time()-t0:.0f}s)', flush=True)
    return logsumexp(lp[:, 0], 1) - logsumexp(lp[:, 1], 1)

if __name__ == '__main__':
    mode = sys.argv[1]
    t0 = time.time(); cells_tr = cell_ids(tr); cells_te = cell_ids(te); print(f'tokenised cells in {time.time()-t0:.0f}s', flush=True)
    lens = [len(make_seq(cells_tr, i, np.arange(len(FEATS)), 1)) for i in range(2000)]
    print(f'tokens per row: mean {np.mean(lens):.0f} max {max(lens)}', flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL).to(dev)
    if mode == 'bench':
        os.environ['MAX_STEPS'] = '300'
        a, b = FOLDS[0]
        train(model, cells_tr, a, y[a], 1, log_every=100)
        t1 = time.time(); s = score(model, cells_tr, b[:4000], 0); dt = time.time() - t1
        print(f'scoring: {4000*2*N_ORDERS/dt:,.0f} sequences/s | AUC on 4000 rows after 300 steps: {roc_auc_score(y[b[:4000]], s):.4f}')
    elif mode == 'fold':
        k, epochs = int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 1
        frac = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
        a, b = FOLDS[k]
        if frac < 1:
            a = np.random.default_rng(k).choice(a, int(len(a) * frac), replace=False)
        train(model, cells_tr, a, y[a], max(1, int(epochs)))
        prior = math.log(y[a].mean() / (1 - y[a].mean()))
        oof = score(model, cells_tr, b, 100 + k) + prior
        print(f'fold {k} OOF AUC {roc_auc_score(y[b], oof):.5f}', flush=True)
        np.save(f'{OUT}/oof_fold{k}.npy', oof); np.save(f'{OUT}/idx_fold{k}.npy', b)
        tst = score(model, cells_te, np.arange(NTE), 200 + k) + prior
        np.save(f'{OUT}/test_fold{k}.npy', tst)
        print(f'fold {k} done in {(time.time()-t0)/60:.0f} min', flush=True)
