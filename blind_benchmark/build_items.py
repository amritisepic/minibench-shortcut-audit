"""Build every benchmark item. No model is touched here.

Run with PYTHONHASHSEED=0 and python -B. Writes items.jsonl and build_report.json.
"""
import json, os, random, re, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "upstream", "Geometric-Reasoner-124M")
sys.path.insert(0, os.path.abspath(REPO))

if os.environ.get("PYTHONHASHSEED") != "0":   # the makers' generator iterates over sets, so fix the hash seed
    import subprocess
    sys.exit(subprocess.run([sys.executable, *sys.argv], env={**os.environ, "PYTHONHASHSEED": "0"}).returncode)
import tiktoken, types as _types
# The repo's qsd_generators/__init__.py imports a package ("qsd") that is not installed here.
# Register a bare parent package so only the minibench sub-package is imported. The repo is untouched.
_pkg = _types.ModuleType("qsd_generators")
_pkg.__path__ = [os.path.join(os.path.abspath(REPO), "qsd_generators")]
sys.modules["qsd_generators"] = _pkg
from qsd_generators.minibench import generate as G, vocabulary as V
from perturbation_paradigm.minibench_demo import load_minibench_runtime, build_perturbation_candidates

sys.path.insert(0, HERE)
from solver import solve, NOVEL_PROPS, MAKER_PROPS


ENC = tiktoken.get_encoding("gpt2")
MAX_Q_TOKENS = 1000
FROZEN = os.path.join(REPO, "demo", "data", "curriculum", "test-curriculum.jsonl")
TASKS = ["C1", "C2", "C4", "D1", "D2", "D3"]

# L1-L5 are the generator's own presets. L6-L10 hop ranges are read off the frozen set's
# metadata; the distractor ranges for L6-L10 are inferred (upper bound from the frozen set,
# lower bound 15 as in L5), because the level spec file was not located.
PRESETS = dict(G.DIFFICULTY_PRESETS)
for lab, hops, dist in [("L6", (6, 7), (15, 22)), ("L7", (7, 8), (15, 25)), ("L8", (8, 9), (15, 30)),
                        ("L9", (9, 10), (15, 35)), ("L10", (10, 12), (15, 40))]:
    PRESETS[lab] = {"hop_count": hops, "distractor_density": dist, "entity_mode": "dual",
                    "premise_order": "chain_last"}
G.DIFFICULTY_PRESETS.update(PRESETS)
RUNTIME = load_minibench_runtime(None)

items, report = [], {"excluded": Counter(), "counts": {}}
frozen_rows = [json.loads(l) for l in open(FROZEN, encoding="utf-8")]
frozen_prompts = {r[s]["prompt"] for r in frozen_rows for s in ("original", "perturbed")}


def ntok(p):
    return len(ENC.encode(p + "\n"))


def check(prompt, gold, allow=("derived", "derived_reverse")):
    """Gold must equal the independent solver's label and be derivable; prompt must fit."""
    lab, st = solve(prompt)
    if st not in allow:
        return "status_" + st
    if lab != gold:
        return "label_mismatch"
    if ntok(prompt) > MAX_Q_TOKENS:
        return "too_long"
    return None


def add_pair(sub, idx, pa, ga, pb, gb, meta, allow=("derived", "derived_reverse")):
    for p, g in ((pa, ga), (pb, gb)):
        err = check(p, g, allow)
        if err:
            report["excluded"][f"{sub}:{err}"] += 1
            return False
    if ga == gb:
        report["excluded"][f"{sub}:no_flip"] += 1
        return False
    pid = f"{sub}-{idx:04d}"
    for mem, p, g in (("a", pa, ga), ("b", pb, gb)):
        items.append({"id": f"{pid}-{mem}", "subtest": sub, "pair_id": pid, "member": mem, "prompt": p,
                      "gold": g, "solver_status": solve(p)[1], "n_tokens": ntok(p), "meta": meta})
    return True


# ---------------------------------------------------------------- S0: harness check on frozen pairs
for lvl in range(1, 11):
    for j in range(3):
        fam = TASKS[(lvl * 3 + j) % 6]
        r = next(r for r in frozen_rows if r["family"] == fam and r["ext"]["x-demo-level-ordinal"] == lvl)
        add_pair("S0_frozen", len([i for i in items if i["subtest"] == "S0_frozen"]) // 2,
                 r["original"]["prompt"], r["original"]["answer"], r["perturbed"]["prompt"],
                 r["perturbed"]["answer"], {"family": fam, "level": lvl, "frozen_pair_id": r["pair_id"]})


# ---------------------------------------------------------------- maker generator + maker flips
def maker_flips(level, base_seed, n):
    probs = G.generate_dataset(n=n, tasks=TASKS, difficulties=[level], split="eval",
                               base_seed=base_seed, d1_include_both_queries=True)
    recs = [p.to_eval_record() for p in probs]
    cands = [c for c in build_perturbation_candidates(recs, RUNTIME) if c.expected_behavior == "flip"]
    by = defaultdict(list)
    for c in cands:
        by[c.record["metadata"]["task_type"]].append(c)
    return by


def pick(cands, k, rng, want_first):
    """k candidates, alternating the original answer, no D1 seed used twice, none in the frozen set."""
    cands = list(cands)
    rng.shuffle(cands)
    out, used = [], set()
    want = want_first
    for _ in range(k):
        for c in cands:
            base = re.sub(r"-[ab]$", "", str(c.record["id"]))
            if base in used or c.record["prompt"] in frozen_prompts or c.perturbed_prompt in frozen_prompts:
                continue
            if c.record["expected"] != want and any(
                    x.record["expected"] == want and re.sub(r"-[ab]$", "", str(x.record["id"])) not in used
                    for x in cands):
                continue
            out.append(c); used.add(base)
            break
        want = "False" if want == "True" else "True"
    return out


# ---------------------------------------------------------------- S1: in-distribution control
s1_pairs = []
n1 = 0
for lvl in range(1, 11):
    by = maker_flips(f"L{lvl}", 73100000 + lvl, 260)
    rng = random.Random(9100 + lvl)
    for ti, task in enumerate(TASKS):
        want = "True" if (lvl + ti) % 2 == 0 else "False"
        for c in pick(by[task], 5, rng, want):
            md = c.record["metadata"]
            meta = {"family": task, "level": lvl, "hop_count": md.get("hop_count"),
                    "vocab_family": md.get("vocab_family"), "seed": md.get("seed"),
                    "perturbation": dict(c.modification).get("role")}
            if add_pair("S1_indist", n1, c.record["prompt"], c.record["expected"], c.perturbed_prompt,
                        c.perturbed_expected, meta, allow=("derived", "derived_reverse", "cwa")):
                s1_pairs.append((f"S1_indist-{n1:04d}", c, meta))
                n1 += 1

# ---------------------------------------------------------------- helpers for surface edits
NAMES = set(V.ENTITY_NAMES)


def split_prompt(prompt):
    s = [x.strip() for x in prompt.split(".") if x.strip()]
    prem, q = s[:-1], s[-1]
    ent = [x for x in prem if re.fullmatch(r"(\w+) is an? \w+", x) and x.split()[0] in NAMES]
    non = [x for x in prem if x not in ent]
    assert prem[len(non):] == ent, "entity declarations are expected last"
    return non, ent, q


def join(non, ent, q):
    return ". ".join(non + ent + [q]) + "."


def plural(t, fam):
    return V.pluralize(t, fam)


def retemplate(sent, fam, rng):
    """Re-render an is-a or property premise in a different one of the makers' own templates."""
    rev = {plural(t, fam): t for t in V.VOCAB_FAMILIES[fam]["types"]}
    m = re.fullmatch(r"(Each|Every) (\w+) is an? (\w+)", sent)
    if m:
        x, y = m.group(2), m.group(3)
        opts = [o for o in ("plural", "each", "every") if o != m.group(1).lower()]
        t = rng.choice(opts)
        return (f"{plural(x, fam).capitalize()} are {plural(y, fam)}" if t == "plural"
                else f"{t.capitalize()} {x} is a {y}")
    m = re.fullmatch(r"Every (\w+) is (not )?(\w+)", sent)
    if m and m.group(3) in MAKER_PROPS:
        return f"{plural(m.group(1), fam).capitalize()} are {m.group(2) or ''}{m.group(3)}"
    m = re.fullmatch(r"(\w+) are (not )?(\w+)", sent)
    if m and m.group(1).lower() in rev:
        x = rev[m.group(1).lower()]
        if m.group(3) in MAKER_PROPS:
            return f"Every {x} is {m.group(2) or ''}{m.group(3)}"
        if m.group(2) is None and m.group(3) in rev:
            return f"{rng.choice(['Each', 'Every'])} {x} is a {rev[m.group(3)]}"
    return sent


# ---------------------------------------------------------------- S2: surface invariance
rng2 = random.Random(2202)
by_fam = defaultdict(list)
for pid, c, meta in s1_pairs:
    by_fam[meta["family"]].append((pid, c, meta))
n2 = 0
for fam in TASKS:
    chosen = rng2.sample(by_fam[fam], 25)
    for k, (pid, c, meta) in enumerate(chosen):
        mem = "a" if k % 2 == 0 else "b"
        prompt = c.record["prompt"] if mem == "a" else c.perturbed_prompt
        gold = c.record["expected"] if mem == "a" else c.perturbed_expected
        non, ent, q = split_prompt(prompt)
        sh = list(non)
        for _ in range(20):
            rng2.shuffle(sh)
            if sh != non:
                break
        variants = {"S2a_shuffle": join(sh, ent, q),
                    "S2b_retemplate": join([retemplate(s, meta["vocab_family"], rng2) for s in non], ent, q)}
        for sub, p in variants.items():
            err = check(p, gold, allow=("derived", "derived_reverse", "cwa"))
            if err or p == prompt:
                report["excluded"][f"{sub}:{err or 'unchanged'}"] += 1
                continue
            items.append({"id": f"{sub}-{n2:04d}", "subtest": sub, "pair_id": None, "member": None,
                          "prompt": p, "gold": gold, "solver_status": solve(p)[1], "n_tokens": ntok(p),
                          "base_id": f"{pid}-{mem}", "meta": meta})
        n2 += 1

# ---------------------------------------------------------------- S3: decoy property on an unreachable type
rng3 = random.Random(3303)
n3 = 0
for pid, c, meta in s1_pairs:
    if meta["family"] not in ("C1", "C2"):
        continue
    fam = meta["vocab_family"]
    pa, pb = c.record["prompt"], c.perturbed_prompt
    na, ent, q = split_prompt(pa)
    nb, _, _ = split_prompt(pb)
    diff = [i for i in range(len(na)) if na[i] != nb[i]]
    assert len(diff) == 1
    real_neg_a = " not " in na[diff[0]]
    qp = q.split()[-1]
    words = set(re.findall(r"\w+", pa.lower()))
    types = V.VOCAB_FAMILIES[fam]["types"]
    present = [t for t in types if t in words or plural(t, fam) in words]
    fresh = [t for t in types if t not in words and plural(t, fam) not in words]
    u, w = rng3.choice(fresh), rng3.choice(present)
    tmpl = rng3.choice(["plural", "every"])
    def decoy(neg):
        n = "not " if neg else ""
        return f"{plural(u, fam).capitalize()} are {n}{qp}" if tmpl == "plural" else f"Every {u} is {n}{qp}"
    link = rng3.choice([f"{plural(u, fam).capitalize()} are {plural(w, fam)}", f"Each {u} is a {w}",
                        f"Every {u} is a {w}"])
    # decoy goes before the real terminal premise in even pairs, after it in odd pairs,
    # so "first mention" and "last mention" are each right exactly half the time
    before = n3 % 2 == 0
    p1 = rng3.randint(0, diff[0]) if before else rng3.randint(diff[0] + 1, len(na))
    p2 = rng3.randint(0, len(na) + 1)
    def build(non, neg):
        out = list(non); out.insert(p1, decoy(neg)); out.insert(p2, link)
        return join(out, ent, q)
    m3 = dict(meta, base_pair=pid, decoy_type=u, decoy_before_real=before)
    if add_pair("S3_decoy", n3, build(na, not real_neg_a), c.record["expected"],
                build(nb, real_neg_a), c.perturbed_expected, m3):
        n3 += 1


# ---------------------------------------------------------------- own renderers (makers' wording)
def r_isa(x, y, fam, t):
    return f"{plural(x, fam).capitalize()} are {plural(y, fam)}" if t == "plural" else f"{t.capitalize()} {x} is a {y}"


def r_prop(x, p, neg, fam, t):
    n = "not " if neg else ""
    return f"{plural(x, fam).capitalize()} are {n}{p}" if t == "plural" else f"Every {x} is {n}{p}"


def r_ent(name, t):
    return f"{name} is {'an' if t[0] in 'aeiou' else 'a'} {t}"


def node_props(nodes, used, fam, rng):
    out = []
    nodes = list(nodes); rng.shuffle(nodes)
    for t in nodes:
        p = V.sample_properties(rng, 1, exclude=used)
        if not p:
            break
        used.add(p[0])
        out.append(r_prop(t, p[0], rng.choice([True, False]), fam, rng.choice(["plural", "every"])))
    rng.shuffle(out)
    return out


def chain_block(types, term, fam, rng, link_tmpl=None):
    """Makers' chain_last layout: terminal property, then links from the far end back to the start."""
    links = [r_isa(types[i], types[i + 1], fam, (link_tmpl or {}).get(i) or rng.choice(["plural", "each", "every"]))
             for i in range(len(types) - 1)]
    return links, [term] + links[::-1]


# ---------------------------------------------------------------- S4 / S7: two chains, entity picks one
def two_chain_pair(depth, rng, idx):
    fam = rng.choice(list(V.VOCAB_FAMILIES))
    ts = V.sample_types(rng, fam, 2 * (depth + 1))
    A, B = ts[:depth + 1], ts[depth + 1:]
    name = V.sample_entity_name(rng)
    qp = V.sample_properties(rng, 1)[0]
    pol_a = idx % 2 == 0
    qneg = (idx // 2) % 2 == 0
    ta = r_prop(A[-1], qp, not pol_a, fam, rng.choice(["plural", "every"]))
    tb = r_prop(B[-1], qp, pol_a, fam, rng.choice(["plural", "every"]))
    la, ba = chain_block(A, ta, fam, rng)
    lb, bb = chain_block(B, tb, fam, rng)
    extra = node_props(A[:-1] + B[:-1], {qp}, fam, rng)
    if depth <= 5:
        non = la + [ta] + lb + [tb] + extra
        rng.shuffle(non)
        order = "shuffled"
    else:
        blocks = [ba, bb]; rng.shuffle(blocks)
        non = extra + blocks[0] + blocks[1]
        order = "chain_last"
    q = f"True or false: {name} is {'not ' if qneg else ''}{qp}"
    ga = "True" if pol_a != qneg else "False"
    gb = "False" if ga == "True" else "True"
    meta = {"depth": depth, "vocab_family": fam, "premise_order": order}
    return join(non, [r_ent(name, A[0])], q), ga, join(non, [r_ent(name, B[0])], q), gb, meta


for sub, depths, seed in (("S4_chain_select", [2, 3, 5, 6, 9, 12], 4404), ("S7_depth_ood", [14, 16, 18], 7707)):
    rng = random.Random(seed)
    n = 0
    for d in depths:
        made = 0
        while made < 30:
            if add_pair(sub, n, *two_chain_pair(d, rng, n)):
                n += 1; made += 1

# ---------------------------------------------------------------- S5: redirect one mid-chain link
rng5 = random.Random(5505)
n5 = 0
for k in [3, 4, 5, 6, 8, 10]:
    made = 0
    while made < 25:
        fam = rng5.choice(list(V.VOCAB_FAMILIES))
        j = rng5.randint(1, k - 1)          # link a_j -> a_{j+1} is the one redirected
        m = k - j                           # alternative tail has the same remaining depth
        ts = V.sample_types(rng5, fam, k + 1 + m)
        A, C = ts[:k + 1], ts[k + 1:]
        name = V.sample_entity_name(rng5)
        qp = V.sample_properties(rng5, 1)[0]
        pol_a = n5 % 2 == 0
        qneg = (n5 // 2) % 2 == 0
        ta = r_prop(A[-1], qp, not pol_a, fam, rng5.choice(["plural", "every"]))
        tc = r_prop(C[-1], qp, pol_a, fam, rng5.choice(["plural", "every"]))
        tm = rng5.choice(["plural", "each", "every"])
        la, _ = chain_block(A, ta, fam, rng5, {j: tm})
        lc, _ = chain_block(C, tc, fam, rng5)
        la_alt = list(la); la_alt[j] = r_isa(A[j], C[0], fam, tm)
        extra = node_props(A[:-1] + C[:-1], {qp}, fam, rng5)
        if k <= 5:
            perm = list(range(len(la) + len(lc) + 2 + len(extra)))
            rng5.shuffle(perm)
            def lay(links):
                seq = links + [ta] + lc + [tc] + extra
                return [seq[i] for i in perm]
            order = "shuffled"
        else:
            first_a = rng5.choice([True, False])
            def lay(links):
                ba, bc = [ta] + links[::-1], [tc] + lc[::-1]
                return extra + (ba + bc if first_a else bc + ba)
            order = "chain_last"
        q = f"True or false: {name} is {'not ' if qneg else ''}{qp}"
        ga = "True" if pol_a != qneg else "False"
        gb = "False" if ga == "True" else "True"
        meta = {"depth": k, "switch_link": j, "vocab_family": fam, "premise_order": order}
        ent = [r_ent(name, A[0])]
        if add_pair("S5_link_redirect", n5, join(lay(la), ent, q), ga, join(lay(la_alt), ent, q), gb, meta):
            n5 += 1; made += 1

# ---------------------------------------------------------------- S6: unseen vocabulary, trained format
NEW_TYPES = [o + r for r in ["ond", "ebb", "usk", "ept", "ulm", "ang"]
             for o in ["z", "qu", "v", "dr", "gl", "m", "t", "k", "fl", "sn"]]
NEW_NAMES = ["Tom", "Ada", "Bob", "Eve", "Liam", "Nina", "Omar", "Zoe", "Kai", "Ravi"]
all_old = {t for f in V.VOCAB_FAMILIES.values() for t in f["types"]}
assert not (set(NEW_TYPES) & all_old) and not (set(NEW_TYPES) & set(MAKER_PROPS + NOVEL_PROPS))
assert len(NOVEL_PROPS) == len(V.ALL_PROPERTIES) and not set(NOVEL_PROPS) & set(V.ALL_PROPERTIES)


def remap(prompt, fam, rng, props):
    words = set(re.findall(r"\w+", prompt.lower()))
    types = [t for t in V.VOCAB_FAMILIES[fam]["types"] if t in words or plural(t, fam) in words]
    new = rng.sample(NEW_TYPES, len(types))
    mp = {}
    for t, n in zip(types, new):
        mp[t] = n; mp[plural(t, fam)] = n + "s"
    names = rng.sample(NEW_NAMES, len(NEW_NAMES))
    for a, b in zip(V.ENTITY_NAMES, names):
        mp[a.lower()] = b.lower()
    if props:
        np_ = rng.sample(NOVEL_PROPS, len(NOVEL_PROPS))
        for a, b in zip(V.ALL_PROPERTIES, np_):
            mp[a] = b
    def sub(m):
        w = m.group(0)
        if w.lower() not in mp:
            return w
        r = mp[w.lower()]
        return r.capitalize() if w[0].isupper() else r
    return lambda text: re.sub(r"\w+", sub, text)


pool = defaultdict(list)
for lvl in (2, 3, 4):
    by = maker_flips(f"L{lvl}", 73600000 + lvl, 260)
    for task in ("C1", "C2", "D1", "D3"):
        pool[task] += [(lvl, c) for c in by[task]]
rng6 = random.Random(6606)
n6 = {"S6a_new_types_names": 0, "S6b_new_types_names_props": 0}
for ti, task in enumerate(("C1", "C2", "D1", "D3")):
    picked = pick([c for _, c in pool[task]], 38, rng6, "True" if ti % 2 == 0 else "False")
    lv = {id(c): l for l, c in pool[task]}
    for k, c in enumerate(picked):
        sub = "S6a_new_types_names" if k % 2 == 0 else "S6b_new_types_names_props"
        fam = c.record["metadata"]["vocab_family"]
        f = remap(c.record["prompt"] + " " + c.perturbed_prompt, fam, rng6, props=sub.startswith("S6b"))
        meta = {"family": task, "level": lv[id(c)], "hop_count": c.record["metadata"].get("hop_count"),
                "source_vocab_family": fam}
        if add_pair(sub, n6[sub], f(c.record["prompt"]), c.record["expected"], f(c.perturbed_prompt),
                    c.perturbed_expected, meta, allow=("derived", "cwa")):
            n6[sub] += 1

# ---------------------------------------------------------------- write
ids = [i["id"] for i in items]
assert len(ids) == len(set(ids))
assert len({i["prompt"] for i in items}) == len(items), "duplicate prompts"
cnt = defaultdict(lambda: Counter())
for i in items:
    cnt[i["subtest"]]["n"] += 1
    cnt[i["subtest"]][i["gold"]] += 1
    cnt[i["subtest"]]["status_" + i["solver_status"]] += 1
    cnt[i["subtest"]]["max_tokens"] = max(cnt[i["subtest"]]["max_tokens"], i["n_tokens"])
report["counts"] = {k: dict(v) for k, v in cnt.items()}
report["excluded"] = dict(report["excluded"])
report["total_prompts"] = len(items)
lv_tok = defaultdict(list)
for i in items:
    if i["subtest"] == "S1_indist":
        lv_tok[i["meta"]["level"]].append(i["n_tokens"])
report["S1_tokens_by_level_min_max"] = {k: [min(v), max(v)] for k, v in lv_tok.items()}
with open(os.path.join(HERE, "items.jsonl"), "w", encoding="utf-8") as f:
    for i in items:
        f.write(json.dumps(i) + "\n")
json.dump(report, open(os.path.join(HERE, "build_report.json"), "w"), indent=1)
print(json.dumps(report, indent=1))
