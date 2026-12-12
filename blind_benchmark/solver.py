"""Independent symbolic solver for MiniBench-style True/False puzzles.

Written for the fable_bench audit. Shares no code with the makers' verifier.
It reads only the prompt text plus a property lexicon (a word list).

solve(prompt) -> (label, status)
  status = "derived"        answer follows from the premises by forward chaining
           "derived_reverse" comparative question refuted by the reverse order
           "cwa"            question property/relation not derivable; label is the
                            closed-world default (False for a positive question)
           "contradictory"  both polarities derivable with no resolving rule
           "unparsed"       a sentence did not match any known template
"""
import re

MAKER_PROPS = ["blue", "red", "brown", "orange", "small", "large", "metallic", "wooden",
               "luminous", "liquid", "transparent", "opaque", "nervous", "happy", "feisty",
               "shy", "bright", "dull", "sweet", "sour", "spicy", "bitter", "floral",
               "fruity", "earthy", "hot", "cold", "temperate", "kind", "mean", "angry",
               "aggressive"]
NOVEL_PROPS = ["green", "purple", "yellow", "pink", "tiny", "huge", "plastic", "golden",
               "glowing", "solid", "clear", "cloudy", "calm", "sleepy", "brave", "timid",
               "shiny", "faded", "salty", "sugary", "tangy", "bland", "leafy", "smoky",
               "musty", "warm", "chilly", "mild", "gentle", "rude", "grumpy", "fierce"]
LEXICON = set(MAKER_PROPS) | set(NOVEL_PROPS)


def sing(w):
    """Singular of a word found in a plural slot."""
    w = w.lower()
    if w.endswith("puses"):
        return w[:-2]
    if w.endswith("s"):
        return w[:-1]
    return w


def parse(prompt):
    kb = dict(isa=[], prop=[], cond=[], inter=[], trans=[], ent=[], q=None, bad=[])
    sents = [s.strip() for s in prompt.replace("\n", " ").split(".") if s.strip()]
    for s in sents:
        m = re.fullmatch(r"True or false: (\w+) is (\w+) than (\w+)", s)
        if m:
            kb["q"] = ("rel", m.group(1), m.group(2), m.group(3)); continue
        m = re.fullmatch(r"True or false: (\w+) is (not )?(\w+)", s)
        if m:
            kb["q"] = ("prop", m.group(1), m.group(3), m.group(2) is not None); continue
        m = re.fullmatch(r"Every thing that is both an? (\w+) and an? (\w+) is (not )?(\w+)", s)
        if m:
            kb["inter"].append((m.group(1), m.group(2), m.group(4), m.group(3) is None)); continue
        m = re.fullmatch(r"Things that are both (\w+) and (\w+) are (not )?(\w+)", s)
        if m:
            kb["inter"].append((sing(m.group(1)), sing(m.group(2)), m.group(4), m.group(3) is None)); continue
        m = re.fullmatch(r"If an? (\w+) is (\w+) then it is an? (\w+)", s)
        if m:
            kb["cond"].append((m.group(1), m.group(2), m.group(3))); continue
        m = re.fullmatch(r"(\w+) are (\w+) than (\w+)", s)
        if m:
            kb["trans"].append((m.group(2), sing(m.group(1)), sing(m.group(3)))); continue
        m = re.fullmatch(r"(Each|Every) (\w+) is an? (\w+)", s)
        if m:
            kb["isa"].append((m.group(2), m.group(3))); continue
        m = re.fullmatch(r"Every (\w+) (\w+) is an? (\w+)", s)
        if m and m.group(1) in LEXICON:
            kb["cond"].append((m.group(2), m.group(1), m.group(3))); continue
        m = re.fullmatch(r"Every (\w+) is (not )?(\w+)", s)
        if m and m.group(3) in LEXICON:
            kb["prop"].append((m.group(1), m.group(3), m.group(2) is None)); continue
        m = re.fullmatch(r"([A-Z]\w*) is an? (\w+)", s)
        if m and m.group(1) not in ("Each", "Every", "Things", "If"):
            kb["ent"].append((m.group(1), m.group(2))); continue
        m = re.fullmatch(r"(\w+) are not (\w+)", s)
        if m and m.group(2) in LEXICON:
            kb["prop"].append((sing(m.group(1)), m.group(2), False)); continue
        m = re.fullmatch(r"(\w+) are (\w+)", s)
        if m:
            if m.group(2) in LEXICON:
                kb["prop"].append((sing(m.group(1)), m.group(2), True))
            else:
                kb["isa"].append((sing(m.group(1)), sing(m.group(2))))
            continue
        kb["bad"].append(s)
    return kb


def closure(kb, entity):
    types = {t for n, t in kb["ent"] if n == entity}
    props = set()
    changed = True
    while changed:
        changed = False
        for a, b in kb["isa"]:
            if a in types and b not in types:
                types.add(b); changed = True
        for t, p, pos in kb["prop"]:
            if t in types and (p, pos) not in props:
                props.add((p, pos)); changed = True
        for t, p, tgt in kb["cond"]:
            if t in types and (p, True) in props and tgt not in types:
                types.add(tgt); changed = True
    return types, props


def solve(prompt):
    kb = parse(prompt)
    if kb["bad"] or kb["q"] is None:
        return None, "unparsed"
    q = kb["q"]
    if q[0] == "rel":
        _, e1, rel, e2 = q
        gt = {}
        for r, a, b in kb["trans"]:
            if r == rel:
                gt.setdefault(a, set()).add(b)
        def reach(src):
            seen, st = set(), [src]
            while st:
                x = st.pop()
                for y in gt.get(x, ()):
                    if y not in seen:
                        seen.add(y); st.append(y)
            return seen
        t1 = {t for n, t in kb["ent"] if n == e1}
        t2 = {t for n, t in kb["ent"] if n == e2}
        fwd = any(b in reach(a) for a in t1 for b in t2)
        rev = any(a in reach(b) for a in t1 for b in t2)
        if fwd and rev:
            return None, "contradictory"
        if fwd:
            return "True", "derived"
        if rev:
            return "False", "derived_reverse"
        return "False", "cwa"
    _, ent, qp, qneg = q
    types, props = closure(kb, ent)
    pols = {pos for p, pos in props if p == qp}
    fired = {pos for a, b, p, pos in kb["inter"] if p == qp and a in types and b in types}
    if fired:
        pols = fired
    if len(pols) == 2:
        return None, "contradictory"
    if not pols:
        return ("True" if qneg else "False"), "cwa"
    pos = next(iter(pols))
    return ("True" if (pos != qneg) else "False"), "derived"
