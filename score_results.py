"""Score the recorded answers of the altered-puzzle and hidden-step tests. Standard library only.

    python score_results.py                                  our recorded answers
    python score_results.py outputs/altered_answers.jsonl    your own altered-puzzle run

The answer key is not stored here. It is read from Sophontic's test set, which shortcut.py downloads.
"""
import collections, json, math, sys
from pathlib import Path
from shortcut import load

HERE = Path(__file__).resolve().parent
KEY = {(r["pair_id"], side): r[side]["answer"] for r in load() for side in ("original", "perturbed")}


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf8")]


def gold(r):
    if r.get("cond") == "mid":  # our own C4 question: the original side is built True, the other False
        return "True" if r["side"] == "original" else "False"
    return KEY[(r["pair"], r["side"])]


rows = read(sys.argv[1] if len(sys.argv) > 1 else HERE / "results/altered_answers.jsonl")
for r in rows:
    r["ok"] = r["out"] == gold(r)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return f"{100 * (c - h):.0f}-{100 * (c + h):.0f}%"


def table(title, groups):
    print(f"\n{title:44}{'matches':>11}{'rate':>8}{'95% CI':>10}{'both sides':>13}{'says True':>11}")
    for name, x in groups.items():
        k = sum(r["ok"] for r in x); pairs = collections.defaultdict(list)
        for r in x: pairs[(r["cond"], r["pair"])].append(r["ok"])
        full = [v for v in pairs.values() if len(v) == 2]
        true = sum(r["out"] == "True" for r in x)
        both = f"{sum(map(all, full))}/{len(full)}"
        print(f"{name:44}{f'{k}/{len(x)}':>11}{100 * k / len(x):>7.1f}%{wilson(k, len(x)):>10}{both:>13}{100 * true / len(x):>10.0f}%")


LABEL = [("untouched puzzle", ("base", "ends")), ("unrelated clue that contradicts", ("decoy_before", "decoy_after")),
         ("unrelated clue that agrees", ("decoy_same",)), ("unrelated sentence, other topic", ("ctrl",)),
         ("chain deleted (match = old answer)", ("nochain",)), ("person moved away (match = old answer)", ("stranger",)),
         ("C4: ask about the middle of the chain", ("mid",))]
table("ALL FAMILIES", {name: [r for r in rows if r["cond"] in conds] for name, conds in LABEL})
groups = collections.defaultdict(list)
for r in rows: groups[f"{r['cond']:14}{r['family']}"].append(r)
table("BY EDIT AND FAMILY", dict(sorted(groups.items())))
if len(sys.argv) < 2:
    latent = read(HERE / "results/latent_steps.jsonl")
    table("HIDDEN STEPS", {m: [dict(cond=m, pair=r["pair"], out=r[m], ok=r[m] == gold(r)) for r in latent] for m in ("normal", "no_update", "noise", "swap")})
print("\nThe intervals treat answers as independent. They come in pairs, so read them as rough.")
