"""Fetch Sophontic's published code at pinned commits, and optionally the released model (652 MB).

    python get_data.py             code only (about 100 MB, needs git)
    python get_data.py --weights   code and model

Nothing of theirs is copied into this repo. Everything lands in upstream/, which git ignores.
"""
import hashlib, subprocess, sys, urllib.request
from pathlib import Path

UP = Path(__file__).resolve().parent / "upstream"
REPOS = {"Geometric-Reasoner-124M": "df9caf53b5a0f43f6fa61e9fd96b1a74fd497b60",
         "Quantitative-Symbolic-Dynamics": "97bbd423779f41859f4a05fd47658cad5cb86269"}
NAME = "sophontic-reasoner-phase4b-step1000.safetensors"
WEIGHTS = UP / NAME
WEIGHTS_URL = f"https://github.com/SophonticAI/Geometric-Reasoner-124M/releases/download/v1.0.0/{NAME}"
WEIGHTS_SHA256 = "07ec2e4489b3bfdfaf5aa19e5b39221908ae73eae186ea2b7148fb35c78ce843"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def git(folder, *args):
    return subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True, text=True).stdout.strip()


def main():
    for name, commit in REPOS.items():
        folder = UP / name
        if not (folder / ".git").exists():
            folder.mkdir(parents=True, exist_ok=True)
            git(folder, "init", "-q")
        try:
            head = git(folder, "rev-parse", "--verify", "HEAD")
        except subprocess.CalledProcessError:
            head = ""
        if head != commit:
            print("fetching", name)
            git(folder, "fetch", "-q", "--depth", "1", f"https://github.com/SophonticAI/{name}", commit)
            git(folder, "checkout", "-q", "--detach", commit)
        print("ok", name, commit[:8])
    if "--weights" in sys.argv:
        if not WEIGHTS.exists():
            print("downloading the model, 652 MB")
            part = WEIGHTS.with_suffix(".part")
            urllib.request.urlretrieve(WEIGHTS_URL, part)
            part.replace(WEIGHTS)
        if sha256(WEIGHTS) != WEIGHTS_SHA256:
            raise SystemExit(f"{WEIGHTS} does not match the published hash; delete it and run again")
        print("ok", NAME)


if __name__ == "__main__":
    main()
