"""Score the model answers against items.jsonl and print a table. Run build_items.py first.

    python score.py                         our recorded answers
    python score.py my_raw_outputs.jsonl    your own run
"""
import json, math, os, sys
from collections import defaultdict
from baselines import BASELINES

HERE = os.path.dirname(os.path.abspath(__file__))


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson95": wilson(k, n)}


items = [json.loads(l) for l in open(os.path.join(HERE, "items.jsonl"), encoding="utf-8")]
raw = [json.loads(l) for l in open(os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "raw_outputs.jsonl"), encoding="utf-8")]
main = {r["id"]: r for r in raw if r["mode"] in ("single", "batched")}
recheck = [r for r in raw if r["mode"] == "padded_recheck"]
missing = [i["id"] for i in items if i["id"] not in main]


def stats(rows, pred):
    """rows: items; pred: id -> answer string."""
    out = {"accuracy": rate(sum(pred[i["id"]] == i["gold"] for i in rows), len(rows))}
    pairs = defaultdict(list)
    for i in rows:
        if i.get("pair_id"):
            pairs[i["pair_id"]].append(pred[i["id"]] == i["gold"])
    pairs = {k: v for k, v in pairs.items() if len(v) == 2}
    if pairs:
        out["strict_flip"] = rate(sum(all(v) for v in pairs.values()), len(pairs))
        out["both_wrong_pairs"] = sum(not any(v) for v in pairs.values())
    return out


have = [i for i in items if i["id"] in main]
m_pred = {i: r["output"] for i, r in main.items()}
m_fc = {i: ("True" if r["logit_true"] > r["logit_false"] else "False") for i, r in main.items()}
b_pred = {k: {i["id"]: f(i["prompt"]) for i in items} for k, f in BASELINES.items()}

summary = {"n_items": len(items), "n_scored": len(have), "missing": len(missing), "subtests": {}}
subs = []
for i in items:
    if i["subtest"] not in subs:
        subs.append(i["subtest"])
for s in subs:
    rows = [i for i in have if i["subtest"] == s]
    if not rows:
        continue
    e = {"n_prompts": len(rows), "model": stats(rows, m_pred), "model_forced_choice": stats(rows, m_fc),
         "outputs_not_true_false": sum(m_pred[i["id"]] not in ("True", "False") for i in rows),
         "model_said_true": sum(m_pred[i["id"]] == "True" for i in rows),
         "baselines": {k: stats(rows, p) for k, p in b_pred.items()}}
    best = max(e["baselines"], key=lambda k: e["baselines"][k]["accuracy"]["rate"])
    e["best_baseline"] = best
    if rows[0].get("base_id"):
        ok = [i for i in rows if i["base_id"] in main]
        e["agrees_with_base_item"] = rate(sum(m_pred[i["id"]] == m_pred[i["base_id"]] for i in ok), len(ok))
    for key in ("depth", "level", "family", "premise_order", "decoy_before_real"):
        vals = sorted({i["meta"].get(key) for i in rows if i["meta"].get(key) is not None}, key=str)
        if len(vals) > 1:
            e["by_" + key] = {str(v): stats([i for i in rows if i["meta"].get(key) == v], m_pred) for v in vals}
    summary["subtests"][s] = e

if recheck:
    same = sum(r["output"] == main[r["id"]]["output"] for r in recheck if r["id"] in main)
    dmax = max(abs((r["logit_true"] - r["logit_false"]) - (main[r["id"]]["logit_true"] - main[r["id"]]["logit_false"]))
               for r in recheck if r["id"] in main)
    summary["padding_recheck"] = {"n": len(recheck), "same_output": same, "max_abs_logit_diff_change": round(dmax, 5)}

json.dump(summary, open(os.path.join(HERE, "summary.json" if len(sys.argv) < 2 else "my_summary.json"), "w"), indent=1)


def fmt(r):
    return f"{100 * r['rate']:.1f}% [{100 * r['wilson95'][0]:.1f}, {100 * r['wilson95'][1]:.1f}]"


print(f"scored {len(have)}/{len(items)}  padding recheck: {summary.get('padding_recheck')}")
print("subtest | n | model acc | model strict-flip (pairs) | best baseline acc / strict | non-T/F outputs")
for s, e in summary["subtests"].items():
    b = e["baselines"][e["best_baseline"]]
    sf = e["model"].get("strict_flip")
    print(f"{s} | {e['n_prompts']} | {fmt(e['model']['accuracy'])} | "
          f"{(fmt(sf) + ' n=' + str(sf['n'])) if sf else '-'} | {e['best_baseline']} {fmt(b['accuracy'])}"
          f"{(' / ' + fmt(b['strict_flip'])) if 'strict_flip' in b else ''} | {e['outputs_not_true_false']}")
    if "agrees_with_base_item" in e:
        print(f"    agreement with base item: {fmt(e['agrees_with_base_item'])}")
    for key in ("by_depth", "by_decoy_before_real"):
        if key in e:
            print("    " + key + ": " + "; ".join(
                f"{k}: acc {100 * v['accuracy']['rate']:.0f}% strict {100 * v['strict_flip']['rate']:.0f}% (n={v['strict_flip']['n']})"
                for k, v in e[key].items()))
