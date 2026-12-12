"""Score 3,000/3,000 on MiniBench without following the logic. Standard library only.

    python shortcut.py

Downloads the frozen test set from Sophontic's own repo (8.6 MB, pinned commit, hash checked) on first run.
The rule sees only the puzzle text:
  C1, C2, D1, D3  read the one sentence that ends in the asked word; does it say "not"?
  D2              three sentences end in the asked word; read the one that says "both"
  C4              look up the first person's group; is that group ever on the left of "X are taller than Y"?
It never follows an "is a" chain or a comparison chain.
"""
import collections, hashlib, json, re, urllib.request
from pathlib import Path

COMMIT = "df9caf53b5a0f43f6fa61e9fd96b1a74fd497b60"
REL = "demo/data/curriculum/test-curriculum.jsonl"
URL = f"https://raw.githubusercontent.com/SophonticAI/Geometric-Reasoner-124M/{COMMIT}/{REL}"
SHA256 = "ac390874bf76eda7c0c8c6d16e87d2954ac51eabce885818e59e46412bdec7b4"
FILE = Path(__file__).resolve().parent / "upstream" / "test-curriculum.jsonl"


def load():
    """The 3,000 frozen pairs, exactly as published."""
    if not FILE.exists():
        print("downloading", URL)
        FILE.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL, timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise SystemExit("downloaded file does not match the pinned hash")
        FILE.write_bytes(data)
    data = FILE.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit(f"{FILE} does not match the pinned hash; delete it and run again")
    return [json.loads(line) for line in data.decode("utf8").splitlines()]


def solve(prompt):
    """Return (answer, number of sentences ending in the asked word)."""
    context, question = prompt.split(" True or false: ")
    question = question.rstrip(".")
    sentences = [s.strip() for s in context.rstrip(".").split(". ")]
    compare = re.match(r"(\w+) is (\w+) than (\w+)$", question)
    if compare:  # C4
        group = next(s.split()[-1] for s in sentences if s.startswith(compare[1] + " is a"))
        left = {s.split()[0].lower() for s in sentences if " than " in s}
        return any(w.startswith(group) for w in left), None
    words = question.split()
    hits = [s for s in sentences if s.split()[-1] == words[-1]]
    if not hits:  # never happens in the frozen set; some freshly generated puzzles never mention the asked word
        return False, 0
    clue = ([s for s in hits if " both " in s] or hits)[0]
    return (" not " in clue) == ("not" in words), len(hits)


def main():
    rows = load()
    flips, total, answers = collections.Counter(), collections.Counter(), 0
    for r in rows:
        right = [("True" if solve(r[s]["prompt"])[0] else "False") == r[s]["answer"] for s in ("original", "perturbed")]
        answers += sum(right)
        total[r["family"]] += 1
        flips[r["family"]] += all(right)
    for f in sorted(total):
        print(f"{f}  strict flips {flips[f]}/{total[f]}")
    print(f"TOTAL strict flips {sum(flips.values())}/{len(rows)}   single answers {answers}/{2 * len(rows)}")


if __name__ == "__main__":
    main()
