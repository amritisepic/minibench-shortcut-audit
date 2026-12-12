"""Fresh puzzles from their generator: (1) own rule, (2) their symbolic checker on full vs reduced prompts,
(3) generic learned baseline (hashed sparse logistic regression, plain Python) trained on fresh, tested on frozen.
Needs: python get_data.py. Run: python learned_baseline.py"""
import sys, json, math, random, collections, io, contextlib
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G = HERE/'upstream/Geometric-Reasoner-124M'
sys.path[:0] = [str(HERE), str(G), str(G.parent/'Quantitative-Symbolic-Dynamics')]
with contextlib.redirect_stdout(io.StringIO()):
    import shortcut_checks as A
from qsd_generators.minibench.generate import generate_dataset
from qsd_generators.minibench.verify import verify_problem
rows = A.rows
frozen = {r[s]['prompt'] for r in rows for s in ('original', 'perturbed')}

def fresh(n, seed, split='train'):
    with contextlib.redirect_stderr(io.StringIO()):
        ps = generate_dataset(n, ['C1', 'C2', 'C4', 'D1', 'D2', 'D3'], ['L1', 'L2', 'L3', 'L4', 'L5'], split=split, base_seed=seed, d1_include_both_queries=True)
    return [(p.metadata['task_type'], p.prompt, str(p.expected)) for p in ps]

# (1) own rule on fresh puzzles
test = fresh(6000, 777001) + fresh(6000, 777002)
n = collections.Counter(); ok = collections.Counter(); absent = [0, 0]
for t, p, e in test:
    g = ('True' if A.rule(p) else 'False') == e; n[t] += 1; ok[t] += g
    S, q = A.split(p)
    if t == 'D3' and not any(s.split()[-1] == q[-1] for s in S): absent[0] += 1; absent[1] += g
print('OWN RULE on 12000 fresh generator puzzles (L1-L5 presets):', {t: f'{ok[t]}/{n[t]}' for t in sorted(n)}, 'TOTAL', sum(ok.values()), '/', sum(n.values()))
print(' of which D3 "asked word never appears" items:', absent[0], 'correct', absent[1])
print(' fresh prompts that are verbatim in frozen set:', sum(p in frozen for _, p, _ in test))

# (2) their checker: gold on frozen; and on reduced prompts (chain deleted) does THEIR checker still derive gold?
v = collections.Counter(); vr = collections.Counter()
for r in rows:
    for s in ('original', 'perturbed'):
        v[r['family']] += verify_problem(r[s]['prompt'], r[s]['answer'])
        vr[r['family']] += verify_problem(A.reduce(r[s]['prompt'])[0], r[s]['answer'])
print('THEIR checker agrees with frozen gold (/1000 per family):', dict(v))
print('THEIR checker still derives gold after chain deleted (reduced prompts):', dict(vr), '(rule: 1000 each)')

# (3) generic learned baseline
def feats(prompt, join=False):
    S, q = A.split(prompt); S = [s.split() for s in S]
    a = q[-1]; qp = q[-2]; F = ['bias', 'qp=' + qp]
    cnt = collections.Counter(); both = collections.Counter()
    for s in S:
        for i, w in enumerate(s):
            if w == a:
                pv = s[i-1] if i else '<s>'; nx = s[i+1] if i+1 < len(s) else '</s>'
                cnt[pv] += 1
                if 'both' in s: both[pv] += 1
                F.append(f'nx={nx}|{qp}' if nx in ('</s>', 'is') else f'nx=<w>|{qp}')
    for pv, k in cnt.items(): F += [f'pv={pv}#{k}|{qp}', f'pv={pv}|{qp}']
    for pv, k in both.items(): F.append(f'bothpv={pv}|{qp}')
    F.append(f'nocc={min(sum(cnt.values()), 4)}|{qp}')
    if join:   # one generic join: for each capitalised question name, the word it is declared as; where that word sits in other sentences
        for slot, name in (('n1', q[0]), ('n2', q[-1])):
            for s in S:
                if s[0] == name and len(s) == 4:
                    c = s[-1]
                    F.append(f'{slot}:first={min(sum(x[0].lower().startswith(c) for x in S if x is not s), 2)}|{qp}')
                    F.append(f'{slot}:last={min(sum(x[-1].lower().startswith(c) for x in S if x is not s), 2)}|{qp}')
    return F

def train(data, join, epochs=6, lr=0.3, seed=0):
    w = collections.defaultdict(float); rnd = random.Random(seed)
    X = [(feats(p, join), 1.0 if e == 'True' else 0.0) for _, p, e in data]
    for ep in range(epochs):
        rnd.shuffle(X)
        for F, y in X:
            z = sum(w[f] for f in F); pr = 1/(1+math.exp(-max(-30, min(30, z)))); g = (pr - y) * lr
            for f in F: w[f] -= g
    return w
def pred(w, p, join): return sum(w.get(f, 0.0) for f in feats(p, join)) > 0

for ntrain in (200, 1000, 6000):
    tr = fresh(ntrain, 424242)
    for join in (False, True):
        w = train(tr, join)
        tot, single, fam, lev = A.score(lambda p: pred(w, p, join))
        hi = sum(v for (f, l), v in lev.items() if l > 5)
        print(f'LEARNED LR  train={ntrain:5d} fresh L1-L5  join={join!s:5}  nfeat={len(w):4d}  frozen strict {tot}/3000 single {single}/6000  by family {dict(sorted(fam.items()))}  L6-L10 strict {hi}/1500')
        # mutation: train on shuffled labels
    rnd = random.Random(1); lab = [e for _, _, e in tr]; rnd.shuffle(lab)
    w = train([(t, p, l) for (t, p, _), l in zip(tr, lab)], True)
    print(f'   mutation (training labels shuffled, join=True): frozen strict {A.score(lambda p: pred(w, p, True))[0]}/3000')
w = train(fresh(6000, 424242), True)
print('top weights:', sorted(((round(v, 2), k) for k, v in w.items()), key=lambda x: -abs(x[0]))[:14])
