"""Run the same rule on 30,000 new puzzles from Sophontic's published generator. Needs: python get_data.py"""
import collections, sys
from pathlib import Path
from shortcut import solve

sys.dont_write_bytecode = True
UP = Path(__file__).resolve().parent / "upstream"
sys.path[:0] = [str(UP / "Geometric-Reasoner-124M"), str(UP / "Quantitative-Symbolic-Dynamics")]
from qsd_generators.minibench.generate import generate_dataset

FAMILIES = ["C1", "C2", "C4", "D1", "D2", "D3"]
LEVELS = ["L1", "L2", "L3", "L4", "L5"]  # the generator has presets for these five only
right, total, absent = collections.Counter(), collections.Counter(), 0
for seed in (101, 202, 303):
    for p in generate_dataset(10000, FAMILIES, LEVELS, split="train", base_seed=seed):
        family = p.id.split("-")[2].upper()
        answer, hits = solve(p.prompt)
        absent += hits == 0
        total[family] += 1
        right[family] += str(answer) == str(p.expected)
for f in sorted(total):
    print(f"{f}  {right[f]}/{total[f]}")
print(f"TOTAL {sum(right.values())}/{sum(total.values())}")
print(f"puzzles that never mention the asked word (the rule answers False): {absent}")
