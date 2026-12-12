"""Simple non-neural baselines. Each reads only the prompt text; none follows a chain."""
import re


def _sents(prompt):
    s = [x.strip() for x in prompt.split(".") if x.strip()]
    return s[:-1], s[-1]


def always_true(prompt):
    return "True"


def always_false(prompt):
    return "False"


def not_parity(prompt):
    """True iff the prompt holds an even number of the word 'not'."""
    return "True" if len(re.findall(r"\bnot\b", prompt)) % 2 == 0 else "False"


def _lookup(prompt, pick):
    prem, q = _sents(prompt)
    m = re.fullmatch(r"True or false: (\w+) is (\w+) than (\w+)", q)
    if m:
        # comparative: True iff the first entity's type is the subject of some "than" premise
        e1 = m.group(1)
        t1 = None
        for s in prem:
            d = re.fullmatch(rf"{e1} is an? (\w+)", s)
            if d:
                t1 = d.group(1)
        if t1 is None:
            return "True"
        for s in prem:
            c = re.fullmatch(r"(\w+) are \w+ than \w+", s)
            if c and c.group(1).lower() in (t1 + "s", t1 + "es"):
                return "True"
        return "False"
    m = re.fullmatch(r"True or false: (\w+) is (not )?(\w+)", q)
    qneg, qp = m.group(2) is not None, m.group(3)
    hits = [s for s in prem if s.split()[-1] == qp and not re.fullmatch(r"[A-Z]\w* is an? \w+", s)]
    both = [s for s in hits if " both " in s]
    if both:
        hits = both
    if not hits:
        pos = False
    else:
        s = hits[0] if pick == "first" else hits[-1]
        pos = " not " not in s
    return "True" if pos != qneg else "False"


def lookup_first(prompt):
    """Find the first premise that asserts the queried property; read its polarity. No chaining."""
    return _lookup(prompt, "first")


def lookup_last(prompt):
    """Same, using the last such premise."""
    return _lookup(prompt, "last")


BASELINES = {"always_true": always_true, "always_false": always_false, "not_parity": not_parity,
             "lookup_first": lookup_first, "lookup_last": lookup_last}
