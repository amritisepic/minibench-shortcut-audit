"""Independent rewrite of the rule by a separate Claude agent, plus sanity checks that try to break it. Standard library only.
Run: python shortcut_checks.py"""
import json, random, collections, sys
from pathlib import Path
from shortcut import load
rows = load()

def split(prompt):
    ctx, q = prompt.split(' True or false: ')
    sents = [s.strip().rstrip('.') for s in ctx.split('. ') if s.strip()]
    return sents, q.rstrip('.').split()

def stem(w):
    w = w.lower()
    return w[:-2] if w.endswith('es') and not w.endswith('mes') else w.rstrip('s')

# ---- the uniform rule, written from the claim's wording ----
def rule(prompt, mode='majority', c4='left'):
    """Returns bool. Only argument is the prompt text."""
    S, q = split(prompt)
    if 'than' in q:                                  # comparison question
        n1, n2 = q[0], q[-1]
        cat = {s.split()[0]: s.split()[-1] for s in S if len(s.split()) == 4 and s.split()[1] == 'is'}
        comps = [s.split() for s in S if ' than ' in s]
        if c4 == 'left':    return any(c[0].lower().startswith(cat[n1]) for c in comps)
        if c4 == 'right2':  return any(c[-1].lower().startswith(cat[n2]) for c in comps)   # only 2nd person
        if c4 == 'notright':return not any(c[-1].lower().startswith(cat[n1]) for c in comps)
        if c4 == 'firstmention':                       # no parsing of sides at all: whose category is mentioned first in the text
            txt = ' '.join(' '.join(c).lower() for c in comps)
            return txt.find(cat[n1]) < txt.find(cat[n2])
        if c4 == 'true': return True
    prop, qneg = q[-1], 'not' in q
    hits = [s for s in S if s.split()[-1] == prop]
    if not hits: return qneg                        # word never asserted -> "is P" false
    negs = [(' not ' in ' '+s+' ') for s in hits]
    if mode == 'majority': neg = sum(negs)*2 > len(negs)          # no special case for "both"
    elif mode == 'both':   neg = next((n for s, n in zip(hits, negs) if ' both ' in s), negs[0])
    elif mode == 'first':  neg = negs[0]
    elif mode == 'last':   neg = negs[-1]
    elif mode == 'longest':neg = negs[max(range(len(hits)), key=lambda i: len(hits[i]))]
    elif mode == 'ignoreq':return not (sum(negs)*2 > len(negs))   # ignores question negation
    elif mode == 'flip':   neg = not (sum(negs)*2 > len(negs))    # polarity mutation
    return neg == qneg

def score(fn, labels=None):
    fam = collections.Counter(); lev = collections.Counter(); single = 0
    for i, r in enumerate(rows):
        ok = []
        for j, side in enumerate(('original', 'perturbed')):
            gold = labels[i][j] if labels else r[side]['answer']
            ok.append(('True' if fn(r[side]['prompt']) else 'False') == gold)
        single += sum(ok)
        if all(ok): fam[r['family']] += 1; lev[(r['family'], r['ext']['x-demo-level-ordinal'])] += 1
    return sum(fam.values()), single, fam, lev

print('rows', len(rows))
tot, single, fam, lev = score(rule)
print('OWN RULE (majority polarity of sentences ending in asked word; C4 = first person category ever on left)')
print(' strict', tot, '/ 3000   single', single, '/ 6000')
fams = sorted({r['family'] for r in rows})
print(' fam  ' + ' '.join(f'L{l:<3}' for l in range(1, 11)))
for f in fams: print(' ', f, ' '.join(f'{lev[(f,l)]:<4}' for l in range(1, 11)), '=', fam[f])

print('\nMUTATIONS (strict flips /3000, single /6000)')
print(' polarity flipped (C4 negated too):', score(lambda p: not rule(p))[:2])
rnd = random.Random(0)
lab = [[r['original']['answer'], r['perturbed']['answer']] for r in rows]
flat = [x for l in lab for x in l]; rnd.shuffle(flat)
shl = [flat[2*i:2*i+2] for i in range(len(rows))]
print(' labels shuffled across all 6000:', score(rule, shl)[:2])
sw = [[b, a] for a, b in lab]
print(' labels swapped within pair:', score(rule, sw)[:2])
print(' always True:', score(lambda p: True)[:2], ' random coin:', score(lambda p: rnd.random() < .5)[:2])
print(' ignore question negation:', score(lambda p: rule(p, mode='ignoreq'))[:2])

print('\nRULE VARIANTS per family strict flips')
for name, fn in [('both-special', lambda p: rule(p, 'both')), ('first hit', lambda p: rule(p, 'first')), ('last hit', lambda p: rule(p, 'last')),
                 ('longest hit', lambda p: rule(p, 'longest')), ('C4 only 2nd person on right', lambda p: rule(p, c4='right2')),
                 ('C4 1st not on right', lambda p: rule(p, c4='notright')), ('C4 first-mention order', lambda p: rule(p, c4='firstmention')),
                 ('C4 always True', lambda p: rule(p, c4='true'))]:
    t, s, f, _ = score(fn); print(f' {name:30s}', t, dict(sorted(f.items())))

# ---- what is in the data ----
print('\nDATA FACTS')
nh = collections.defaultdict(collections.Counter); site = collections.Counter(); qends = collections.Counter(); ans = collections.Counter()
for r in rows:
    for side in ('original', 'perturbed'):
        S, q = split(r[side]['prompt']); ans[r[side]['answer']] += 1
        if 'than' in q:
            comps = [s.split() for s in S if ' than ' in s]
            L = {stem(c[0]) for c in comps}; R = {stem(c[-1]) for c in comps}
            top = L - R; bot = R - L
            cat = {s.split()[0]: s.split()[-1] for s in S if len(s.split()) == 4 and s.split()[1] == 'is'}
            ends = {stem(cat[q[0]]), stem(cat[q[-1]])}
            qends[(ends == (top | bot), len(top), len(bot), len({c[2] for c in comps}), q[2] in {c[2] for c in comps})] += 1
        else:
            nh[r['family']][len([s for s in S if s.split()[-1] == q[-1]])] += 1
    b = r['ext']['x-demo-changed-before']; f = r['family']
    S, q = split(r['original']['prompt'])
    if b.startswith('True or false'): site[(f, 'question edited')] += 1
    elif 'than' in q: site[(f, 'name->category declarations swapped')] += 1
    elif b.split()[-1] == q[-1]: site[(f, 'clue sentence (ends with asked word)' + (' [both]' if ' both ' in b else ''))] += 1
    else: site[(f, 'OTHER/chain link')] += 1
print(' gold balance', dict(ans))
print(' sentences ending with asked word, per prompt:', {f: dict(c) for f, c in nh.items()})
print(' perturbation site:', dict(site))
print(' C4 (asked pair == chain endpoints, #tops, #bottoms, #relation words, question relation == premise relation):', dict(qends))

# ---- reduced prompts: delete everything except what the rule reads ----
def reduce(prompt):
    S, q = split(prompt)
    if 'than' in q:
        keep = [s for s in S if ' than ' in s or s.split()[0] == q[0]]          # comparisons + first person's declaration
    else:
        keep = [s for s in S if s.split()[-1] == q[-1]]
    return '. '.join(keep) + '. True or false: ' + ' '.join(q) + '.', len(keep), len(S)
kept = collections.defaultdict(list)
for r in rows:
    _, k, n = reduce(r['original']['prompt']); kept[r['family']].append((k, n))
print('\nREDUCED PROMPTS (all is-a links and distractors deleted): strict', score(lambda p: rule(reduce(p)[0]))[:2])
for f in fams:
    ks = [k for k, _ in kept[f]]; ns = [n for _, n in kept[f]]
    print(f'  {f}: sentences kept mean {sum(ks)/len(ks):.2f} (min {min(ks)}, max {max(ks)}) of mean {sum(ns)/len(ns):.1f}')
